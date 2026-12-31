"""Learn a shared two-input survival function using bond prices as targets.

Run gamma_price_supervised_survival.py --check for a development test, --run for five-fold
selection and the final fit, or --evaluate to refresh the held-out comparison.
See gamma_price_supervised_survival.md. Training requires no survival labels or pretrained weights.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np

import cross_validate_gamma_survival_nn as experiment
import gamma_contracts_to_labels as gamma


DATA = experiment.ROOT
MODEL_NAME = "price_supervised_survival"
MODEL_FILE = f"{MODEL_NAME}.keras"
OUT = DATA / MODEL_NAME
DATES = max(gamma.COUNTS)  # 12. Principal shares the final coupon's date.
CANDIDATES = [(w, r) for w in experiment.ARCHITECTURES for r in experiment.RATES]


def cash_flows(x):
    """Convert raw contracts into [contract, payment, (m, z, discounted amount)]."""
    # Pack in blocks to limit temporary arrays on the 600k dataset. Shuffling
    # the first axis will keep every payment and the price of a bond together.
    packed = np.zeros((len(x), DATES, 3), dtype=np.float32)
    for start in range(0, len(x), 20_000):
        block = x[start:start + 20_000]
        row, points, weights = gamma.payments(block)
        counts = experiment.lengths(block)
        if counts.max() > DATES:
            raise ValueError("Too many payment dates for this pricing layer")
        # counts=[2,1,3] -> first=[0,2,3] -> slot=[0,1,0,0,1,2].
        first = np.cumsum(counts) - counts
        slot = np.arange(len(row)) - first[row]
        packed[start + row, slot, :2] = points
        packed[start + row, slot, 2] = weights
    return packed


def price_model(widths, rate):
    """The only trainable parameters belong to the shared survival network."""
    import gamma_price_vs_survival_nns as nn

    ops = nn.keras.ops
    inputs = nn.keras.Input(shape=(DATES, 3), name="cash_flows")
    # A minibatch of B contracts becomes B*12 pairs, evaluated by ONE network.
    # Each fit starts with fresh weights, independent of the baseline fits.
    base = nn.survival_network(learning_rate=rate, widths=widths)
    # Reuse only the freshly initialized graph. The outer price model owns
    # the optimizer, so no second optimizer state is stored with the core.
    survival = nn.keras.Model(base.input, base.output, name="survival_2d")
    points = ops.reshape(inputs[:, :, :2], (-1, 2))
    probability = ops.reshape(survival(points), (-1, DATES))

    # All operations below belong to the differentiable Keras graph. A zero
    # weight makes both the price and its gradient insensitive to padded slots.
    # The result is (B, 1). Sum over payment dates only, never over contracts.
    price = ops.sum(inputs[:, :, 2] * probability, axis=1, keepdims=True)
    model = nn.keras.Model(inputs, price, name=MODEL_NAME)
    model.compile(optimizer=nn.keras.optimizers.Adam(learning_rate=rate), loss="mse")
    return model


def predict(model, inputs, batch=2048):
    """Bound inference memory for either B contract rows or P survival inputs."""
    return np.concatenate([
        model(inputs[i:i + batch], training=False).numpy().ravel()
        for i in range(0, len(inputs), batch)
    ]).astype(float)


def prices_only(path, indices):
    """The NPZ file can contain just x and y. Do not load 'points' or 's'."""
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x"][indices], data["y"][indices]
    if x.shape != (len(indices), 5) or y.shape != (len(indices),):
        raise ValueError("Expected five contract columns and one normalized price per contract")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite data in price sample")
    return x, y


def partition(fold):
    with np.load(DATA / "contracts_split.npz") as split:
        return experiment.groups(split["dev"], split["fold"], fold)


def fit_prices(path, train, valid, widths, rate, epochs, out):
    """Use contract prices for gradients, early stopping and candidate scoring."""
    import gamma_price_vs_survival_nns as nn

    nn.tf.config.experimental.enable_op_determinism()
    nn.keras.utils.set_random_seed(experiment.SEED)
    out.mkdir(exist_ok=True, parents=True)
    x, y = prices_only(path, np.concatenate([train, valid]))
    n = len(train)
    flows = cash_flows(x)
    model = price_model(widths, rate)
    # Each of the 512 rows in a batch has one label. No extra term in the
    # loss rewards knowing the exact survival curve, even for zero coupons.
    info = nn.fit(model, flows[:n], y[:n, None], epochs, out,
                  validation=(flows[n:], y[n:, None]))
    # nn.fit restores the minimum validation price MSE epoch before saving.
    err = predict(model, flows[n:]) - y[n:]
    info.update(widths=list(widths), rate=rate, train=n, validation=len(valid),
                price_mse=float(np.mean(err**2)), price_mae=float(np.mean(abs(err))),
                seed=experiment.SEED, epoch_limit=epochs, batch=512,
                tf=nn.tf.__version__, keras=nn.keras.__version__)
    return info


def directory(candidate, fold):
    widths, rate = CANDIDATES[candidate]
    if fold is None:
        return OUT / "final"
    shape = "x".join(map(str, widths))
    return OUT / "cv" / f"units_{shape}_lr_{rate}_fold_{fold}"


def worker(candidate, fold):
    out = directory(candidate, fold)
    train, valid = partition(fold)
    info = fit_prices(DATA / "labels.npz", train, valid, *CANDIDATES[candidate],
                      experiment.SURVIVAL_LIMIT, out)
    info["fold"] = fold
    experiment.write_json(out / "metrics.json", info)


def job(candidate, fold):
    """Each completed fit is resumable. TensorFlow exits between fits."""
    out = directory(candidate, fold)
    marker = out / "metrics.json"
    if not (marker.exists() and (out / MODEL_FILE).exists()):
        print("Fitting", out.name, flush=True)
        out.mkdir(exist_ok=True, parents=True)
        command = [sys.executable, "-B", __file__, "--worker", str(candidate)]
        if fold is not None:
            command.extend(["--fold", str(fold)])
        env = dict(os.environ, TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="1",
                   OPENBLAS_NUM_THREADS="1")
        with (out / "fit.log").open("w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = experiment.read_json(marker)
    widths, rate = CANDIDATES[candidate]
    if (result["widths"] != list(widths) or result["rate"] != rate or result["fold"] != fold
            or result["epoch_limit"] != experiment.SURVIVAL_LIMIT or result["seed"] != experiment.SEED):
        raise ValueError(f"Saved fit does not match requested settings in {out}")
    print(f"{out.name} validation price MSE {result['price_mse']:.6g}", flush=True)
    return result


def run(jobs):
    # Check the frozen indices, without calling experiment.prepare(), which
    # computes exact survival probabilities as part of the baseline data checks.
    with np.load(DATA / "contracts_split.npz") as split:
        for key, expected in zip(("dev", "test", "fold"), experiment.split(experiment.SIZE)):
            np.testing.assert_array_equal(split[key], expected)
    scores = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [[pool.submit(job, i, k) for k in range(experiment.FOLDS)]
                 for i in range(len(CANDIDATES))]
        for (widths, rate), group in zip(CANDIDATES, tasks):
            folds = [task.result() for task in group]
            scores.append(dict(widths=widths, rate=rate, folds=folds,
                               price_mse=float(np.mean([f["price_mse"] for f in folds])),
                               price_mae=float(np.mean([f["price_mae"] for f in folds]))))
    winner = min(range(len(scores)), key=lambda i: scores[i]["price_mse"])
    widths, rate = CANDIDATES[winner]
    experiment.write_json(OUT / "selection.json", dict(selected_widths=widths,
                                                        selected_rate=rate, scores=scores))
    job(winner, None)  # Fresh model on the same final split as the baselines.
    evaluate()


def evaluate():
    """Score prices and, only after selection, diagnose latent survival recovery."""
    import gamma_price_vs_survival_nns as nn

    final = OUT / "final"
    selection = experiment.read_json(OUT / "selection.json")
    info = experiment.read_json(final / "metrics.json")
    if info["widths"] != selection["selected_widths"] or info["rate"] != selection["selected_rate"]:
        raise ValueError("Final price-supervised survival network does not match the CV selection")
    model = nn.keras.models.load_model(final / MODEL_FILE, compile=False)
    with np.load(DATA / "contracts_split.npz") as split:
        test = split["test"]
    x, y = prices_only(DATA / "labels.npz", test)
    prices = {}
    cores = {}
    baseline = DATA / "final"
    if (baseline / "training.json").exists():
        # Verify row identity before reporting paired errors. The baseline
        # models are only loaded during evaluation.
        with np.load(baseline / "split.npz") as split:
            np.testing.assert_array_equal(split["test"], test)
            mean, scale = split["mean"], split["scale"]
        with np.load(baseline / "heldout.npz") as held:
            np.testing.assert_array_equal(held["x"], x)
            np.testing.assert_array_equal(held["y"], y)
        direct = nn.keras.models.load_model(baseline / "price_5d.keras", compile=False)
        survival = nn.keras.models.load_model(baseline / "survival_2d.keras", compile=False)
        models = nn.predictors(mean, scale, direct, survival)
        prices["direct_price"] = models["Price NN"](x)
        prices["probability_supervised_survival"] = models["Survival NN"](x)
        cores["probability_supervised_survival"] = survival
    prices[MODEL_NAME] = predict(model, cash_flows(x))
    cores[MODEL_NAME] = model.get_layer("survival_2d")
    # These values are unavailable in market data. Use them exclusively
    # for a post-fit diagnostic on the synthetic Gamma test contracts.
    _, points, _ = gamma.payments(x)
    truth = gamma.exact(points)
    implied = {k: predict(core, points.astype("float32"), 8192) for k, core in cores.items()}

    def table(predictions, target):
        rows = ["| Model | Bias | MAE | MSE | RMSE | P95 AE | P99 AE | Max AE |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for key, values in predictions.items():
            stats = nn.statistics(values, target)
            label = key.replace("_supervised", "-supervised").replace("_", " ").capitalize()
            rows.append(f"| {label} | " + " | ".join(f"{v:.7g}" for v in stats) + " |")
        return rows

    report = ["# Price-supervised survival network", "",
              f"Selected hidden units {tuple(info['widths'])} with Adam rate {info['rate']}. "
              f"The final fit restored epoch {info['best_epoch']} of {info['epochs']}. "
              "Each fold used the same validation bonds for early stopping and scoring.",
              "", f"## {len(selection['scores'][0]['folds'])}-fold validation", "",
              "| Hidden units | Adam rate | Price MSE | Price MAE |",
              "|---|---:|---:|---:|"]
    for row in selection["scores"]:
        report.append(f"| {tuple(row['widths'])} | {row['rate']} | "
                      f"{row['price_mse']:.7g} | {row['price_mae']:.7g} |")
    report += ["", f"## Normalized prices on {len(test):,} test contracts", "",
               "The direct price and probability-supervised survival networks appear "
               "when their saved fits are available.",
               "", *table(prices, y), "",
               f"## Survival recovery at {len(points):,} test payment dates", "",
               "The exact Gamma curve is used only here. The direct price network has no survival output. "
               "Longer payment schedules contribute more observations to this table.",
               "", *table(implied, truth), ""]
    np.savez(final / "predictions.npz", test=test, y=y, **prices)
    (final / "comparison.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


def check():
    """Exercise training on development prices with all survival labels removed."""
    import gamma_price_vs_survival_nns as nn

    train, valid = partition(0)
    x, y = prices_only(DATA / "labels.npz", np.r_[train[:8192], valid[:2048]])
    flows = cash_flows(x)
    assert set(x[:, 3]) == set(gamma.COUNTS)
    np.testing.assert_array_equal((flows[:, :, 2] > 0).sum(axis=1), experiment.lengths(x))
    for widths in experiment.ARCHITECTURES:
        model = price_model(widths, 0.003)
        core = model.get_layer("survival_2d")
        # Compare with a separate flat payment-by-payment NumPy aggregation.
        ref = gamma.price(x[:517], lambda p: predict(core, p.astype("float32")))
        np.testing.assert_allclose(predict(model, flows[:517]), ref, atol=4e-7, rtol=0)
        # Masked slots should have exactly zero sensitivity to m and z.
        batch = nn.tf.Variable(flows[:32])
        with nn.tf.GradientTape() as tape:
            loss = nn.tf.reduce_mean((model(batch) - y[:32, None].astype("float32"))**2)
        gradients = tape.gradient(loss, [batch, *model.trainable_weights])
        assert all(g is not None and np.isfinite(g.numpy()).all() for g in gradients)
        assert any(np.any(g.numpy()) for g in gradients[1:])
        assert not gradients[0].numpy()[:, :, :2][flows[:32, :, 2] == 0].any()
    with tempfile.TemporaryDirectory(dir=DATA, prefix=f"check_{MODEL_NAME}_") as tmp:
        out = Path(tmp)
        path = out / "prices.npz"
        np.savez(path, x=x, y=y)
        info = fit_prices(path, np.arange(8192), np.arange(8192, len(x)),
                          (32, 16), 0.003, 4, out)
        loaded = nn.keras.models.load_model(out / MODEL_FILE, compile=False)
        mse = np.mean((predict(loaded, flows[8192:]) - y[8192:])**2)
        np.testing.assert_allclose(mse, info["price_mse"], rtol=1e-6)
        print("Price-only fit, gradients, padding, aggregation and reload passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="check on development data only")
    mode.add_argument("--run", action="store_true", help="run or resume price-supervised survival fits")
    mode.add_argument("--evaluate", action="store_true", help="score frozen models on the test set")
    mode.add_argument("--worker", type=int, choices=range(len(CANDIDATES)), help=argparse.SUPPRESS)
    parser.add_argument("--fold", type=int, choices=range(experiment.FOLDS), help=argparse.SUPPRESS)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker, args.fold)
    elif args.check:
        check()
    elif args.run:
        run(args.jobs)
    else:
        evaluate()


if __name__ == "__main__":
    main()
