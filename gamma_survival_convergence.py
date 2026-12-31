"""Check the two selected Gamma survival networks with a longer epoch budget.

Use --run to fit from the original seed and evaluate. Use --evaluate to refresh
the report from saved weights. Original CV scores, fits and predictions are read
only. Each fit has an isolated TensorFlow process and its own output directory.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
import subprocess
import sys

import numpy as np

import cross_validate_gamma_survival_nn as baseline
import gamma_price_supervised_survival as pricing
import gamma_contracts_to_labels as gamma


ROOT = baseline.ROOT
OUT = ROOT / "survival_convergence_1000"
LIMIT = 1000
ORIGINAL = {"probability": ROOT / "final", "price": pricing.OUT / "final"}
NAMES = {"probability": "survival_2d", "price": pricing.MODEL_NAME}
KEYS = {"probability": "probability_supervised_survival", "price": pricing.MODEL_NAME}


def selected(kind):
    old = ORIGINAL[kind]
    cv = baseline.read_json(old.parent / "selection.json")
    previous = baseline.read_json(old / ("survival.json" if kind == "probability" else "metrics.json"))
    if (previous["widths"] != cv["selected_widths"] or previous["rate"] != cv["selected_rate"]
            or previous["epochs"] != 200 or previous["fold"] is not None):
        raise ValueError(f"Unexpected original fit for {kind}")
    return previous


def check_split():
    train, valid = pricing.partition(None)
    with np.load(ROOT / "contracts_split.npz") as source, np.load(ROOT / "final/split.npz") as saved:
        for name, rows in [("train", train), ("validation", valid), ("test", source["test"])]:
            np.testing.assert_array_equal(rows, saved[name])
        np.testing.assert_array_equal(np.sort(np.r_[train, valid, saved["test"]]), np.arange(baseline.SIZE))
    if len(train) != 384000 or len(valid) != 96000 or baseline.SEED != 125:
        raise ValueError("The original data split or seed changed")


def train(kind):
    old = selected(kind)
    rate, widths = old["rate"], tuple(old["widths"])
    out = OUT / kind
    out.mkdir(exist_ok=True, parents=True)
    # Fresh fits preserve Adam state and the shuffle stream across epoch 200.
    # Loading the old saved models would instead start from restored weights.
    if kind == "probability":
        baseline.worker(out, "survival", rate, None, widths, survival_limit=LIMIT)
        result = baseline.read_json(out / "survival.json")
    else:
        train_ids, valid_ids = pricing.partition(None)
        result = pricing.fit_prices(ROOT / "labels.npz", train_ids, valid_ids,
                                    widths, rate, LIMIT, out)
    result.update(epoch_limit=LIMIT, patience=50, seed=baseline.SEED, batch=512)
    baseline.write_json(out / "metrics.json", result)


def launch(kind):
    out = OUT / kind
    out.mkdir(exist_ok=True, parents=True)
    if (out / "metrics.json").exists() and (out / (NAMES[kind] + ".keras")).exists():
        return
    # Reproduce the intra-op settings used for the original final fits.
    env = dict(os.environ, TF_NUM_INTRAOP_THREADS="4" if kind == "probability" else "2",
               TF_NUM_INTEROP_THREADS="1")
    if kind == "price":
        env["OPENBLAS_NUM_THREADS"] = "1"
    with (out / "fit.log").open("w") as log:
        subprocess.run([sys.executable, "-B", "-u", __file__, "--worker", kind],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def history(folder, kind):
    path = folder / (NAMES[kind] + "_history.csv")
    with path.open(newline="") as f:
        return np.array([(float(row["loss"]), float(row["val_loss"])) for row in csv.DictReader(f)])


def evaluate():
    import gamma_price_vs_survival_nns as nn

    # Score once both networks have restored their best validation weights.
    # The original test sample has already been used for reporting.
    with np.load(pricing.OUT / "final/predictions.npz") as saved:
        test, y = saved["test"], saved["y"]
        prices = {"Direct price": saved["direct_price"]}
        prior = {k: saved[key] for k, key in KEYS.items()}
    with np.load(ROOT / "final/split.npz") as split:
        np.testing.assert_array_equal(test, split["test"])
    x, labels = pricing.prices_only(ROOT / "labels.npz", test)
    np.testing.assert_array_equal(labels, y)
    _, points, _ = gamma.payments(x)
    truth = gamma.exact(points)
    flows = pricing.cash_flows(x)
    survival = {}
    diagnostics = {}
    for kind, old_dir in ORIGINAL.items():
        previous = selected(kind)
        current = baseline.read_json(OUT / kind / "metrics.json")
        for key in ("widths", "rate", "train", "validation", "trainable"):
            if previous[key] != current[key]:
                raise ValueError(f"{kind} changed {key}")
        h0, h1 = history(old_dir, kind), history(OUT / kind, kind)
        if len(h1) != current["epochs"] or current["best_epoch"] != np.argmin(h1[:, 1]) + 1:
            raise ValueError("History and checkpoint epoch differ")
        matched = np.array_equal(h0, h1[:len(h0)])
        diagnostics[kind] = dict(metrics=current, matched_first_200=matched,
                                 previous_best_epoch=previous["best_epoch"],
                                 old_val=float(h0[:, 1].min()), new_val=float(h1[:, 1].min()))
        for cap, folder in [(200, old_dir), (LIMIT, OUT / kind)]:
            title = f"{kind.capitalize()}-supervised ({cap})"
            model = nn.keras.models.load_model(folder / (NAMES[kind] + ".keras"), compile=False)
            if kind == "price":
                core = model.get_layer("survival_2d")
                values = pricing.predict(model, flows)
            else:
                core = model
                values = nn.predictors(None, None, None, core)["Survival NN"](x)
            if cap == 200:
                np.testing.assert_allclose(values, prior[kind], rtol=0, atol=5e-7)
                values = prior[kind]
            prices[title] = values
            survival[title] = pricing.predict(core, points.astype("float32"), 8192)

    def scores(values, target):
        keys = ("bias", "mae", "mse", "rmse", "p95", "p99", "max")
        return {k: dict(zip(keys, map(float, nn.statistics(v, target)))) for k, v in values.items()}

    price_stats = scores(prices, y)
    survival_stats = scores(survival, truth)
    baseline.write_json(OUT / "results.json", dict(fits=diagnostics, price=price_stats, survival=survival_stats))
    np.savez(OUT / "predictions.npz", test=test, y=y,
             **{KEYS[k]: prices[f"{k.capitalize()}-supervised ({LIMIT})"] for k in KEYS})

    lines = ["# Gamma survival networks with a longer epoch budget", "",
             "Both fits use the original five-fold selections, seed 125, Adam at 0.001, "
             "batch size 512 and patience 50. The split is unchanged with 384,000 training, "
             "96,000 validation and 120,000 test contracts. The direct price baseline is reused. "
             "The test contracts were previously evaluated, so this is a convergence check "
             "on the original sample. There was no new hyperparameter search.", "",
             "| Supervision | Hidden units | Best epoch at 200 | Best epoch at 1,000 | Epochs run | First 200 losses identical | Old best validation MSE | New best validation MSE |",
             "|---|---|---:|---:|---:|---|---:|---:|"]
    for kind, d in diagnostics.items():
        m = d["metrics"]
        lines.append(f"| {kind} | {tuple(m['widths'])} | {d['previous_best_epoch']} | {m['best_epoch']} "
                     f"| {m['epochs']} | {d['matched_first_200']} | {d['old_val']:.7g} | {d['new_val']:.7g} |")
    lines += ["", "Validation MSE uses payment probabilities for probability supervision and "
              "per-contract prices for price supervision. Compare each row across budgets."]
    if (OUT / "validation.png").is_file():
        lines += ["", "![Validation error and running minimum by epoch](validation.png)"]
    for section, data in [("Normalized price errors on 120,000 contracts", price_stats),
                          (f"Survival errors on {len(truth):,} payment dates", survival_stats)]:
        lines += ["", "## " + section, "", "| Network (epoch cap) | MAE | MSE | RMSE | P99 AE | Max AE |",
                  "|---|---:|---:|---:|---:|---:|"]
        for network, s in data.items():
            lines.append(f"| {network} | {s['mae']:.7g} | {s['mse']:.7g} | {s['rmse']:.7g} "
                         f"| {s['p99']:.7g} | {s['max']:.7g} |")
    report = "\n".join(lines) + "\n"
    (OUT / "comparison.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--worker", choices=ORIGINAL, help=argparse.SUPPRESS)
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--evaluate", action="store_true")
    parser.add_argument("--jobs", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    if args.worker:
        train(args.worker)
        return
    check_split()
    if args.run:
        for kind in ORIGINAL:
            print(kind, selected(kind)["widths"], selected(kind)["rate"], flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(launch, ORIGINAL))
    evaluate()


if __name__ == "__main__":
    main()
