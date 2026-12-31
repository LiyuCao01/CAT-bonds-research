"""Gamma price NN versus a two-input monotone survival NN.

Run from CAT_bonds_research with the packages in requirements_gamma_nn.txt.
See Gamma_NN_Comparison.md for the data modes and the paper replication scope.

Follow the data through prepare() -> train() -> predictors() -> evaluate().
For B bonds and P payment records, x has shape (B, 5) and y has shape (B,).
The survival network learns from points of shape (P, 2) and labels s of
shape (P,). Both networks ultimately produce B normalized bond prices.
"""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

import gamma_contracts_to_labels as gamma


ROOT = Path(__file__).resolve().parent
SPLIT_SEED = 125


def price_network():
    """Final fit in Additional Numerical Studies/Out-of-sample accuracy diagnostics."""
    # Use the selected architecture directly. The five standardized columns
    # are r0, lambda, D, coupon count N and maturity T in years.
    model = keras.Sequential(name="price_5d")
    model.add(keras.Input(shape=(5,)))
    # Match the notebook order. ReLU is inside Dense, so batch normalization
    # acts on the activated values. L2 adds 1e-4 * sum(W**2) to the loss for
    # each hidden kernel. Dropout randomly masks 10% of activations in training.
    for width in (256, 128, 64, 32):
        model.add(layers.Dense(width, activation="relu",
                               kernel_regularizer=keras.regularizers.l2(1e-4)))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(0.1))
    # A linear output allows coupon bonds to trade above unit face value.
    model.add(layers.Dense(1))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5),
                  loss="mse", metrics=["mae", "mse"])
    return model


def survival_network(learning_rate=0.003, widths=(32,)):
    """Learn g(-m,z) with nonnegative weights, then S = exp(-m)+(1-exp(-m))*g."""
    inputs = keras.Input(shape=(2,), name="m_z")
    # Column slices keep both arrays shaped (batch, 1). Dropping the second
    # axis could broadcast the zero-event term against every row of g.
    m, z = inputs[:, :1], inputs[:, 1:]
    # m=lambda*u and z=D/BETA. Reverse the sign of m so survival increases
    # in BOTH transformed inputs. The fixed 55 and 20 center and rescale the
    # inputs around the region m near z where trigger risk changes rapidly.
    x = layers.Concatenate()([(55.0 - m) / 20.0, (z - 55.0) / 20.0])
    # tanh and sigmoid are increasing. Positive initial weights and NonNeg
    # constraints after each optimizer step keep every input effect nonnegative.
    # Biases shift the curves without changing the direction of their slopes.
    hidden = x
    for i, width in enumerate(widths):
        # Layer 1 keeps the original initializer. In layer 2, the preceding
        # 32 tanh outputs can all have the same sign. Scale the initial sum
        # to avoid saturating tanh before optimization starts.
        scale = 1.0 if i == 0 else 1.0 / widths[i - 1]
        hidden = layers.Dense(
            width, activation="tanh", kernel_constraint=keras.constraints.NonNeg(),
            kernel_initializer=keras.initializers.RandomUniform(0.2 * scale, 1.5 * scale),
            bias_initializer=keras.initializers.RandomUniform(-1, 1),
        )(hidden)
    g = layers.Dense(1, activation="sigmoid", kernel_constraint=keras.constraints.NonNeg(),
                     kernel_initializer=keras.initializers.Constant(0.15))(hidden)
    # Condition on the event count. If M=0 the bond survives for any D>0.
    # The sigmoid g estimates P(L<D | M>=1). Mixing the two cases gives
    # S(0,z)=1 and exp(-m) <= S(m,z) <= 1. Training targets are full S values.
    atom = keras.ops.exp(-m)
    model = keras.Model(inputs, atom + (1 - atom) * g, name="survival_2d")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    return model


def fit(model, x, y, epochs, output, validation=None):
    """Fit one network, restore its best validation weights and save its history."""
    # Each call starts a fresh patience counter. For the price NN, val_loss
    # includes L2 while val_mse measures prediction error alone. The callback
    # monitors the former to follow the paper's supplementary notebook.
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=50,
                                         restore_best_weights=True)
    log = keras.callbacks.CSVLogger(str(output / (model.name + "_history.csv")))
    def progress(epoch, logs):
        if epoch == 0 or (epoch + 1) % 25 == 0:
            print(f"{model.name} epoch {epoch + 1} of {epochs}, "
                  f"validation loss {logs['val_loss']:.6g}", flush=True)

    start = perf_counter()
    # The price NN reserves the last 20% before shuffling the remaining rows.
    # For survival, pass explicit arrays so the same bonds supply validation
    # even when their coupon counts (and thus payment row counts) differ.
    history = model.fit(x, y, epochs=epochs, batch_size=512, shuffle=True,
                        validation_split=0.2 if validation is None else 0.0,
                        validation_data=validation, callbacks=[
                            stop, log, keras.callbacks.LambdaCallback(on_epoch_end=progress)
                        ], verbose=0)
    # Keras history is zero-indexed. Report one-based epochs. Counting all
    # trainable weights includes the learned scale and shift in each BN layer
    # but excludes the running means and variances used during inference.
    info = dict(seconds=perf_counter() - start, epochs=len(history.epoch),
                best_epoch=int(np.argmin(history.history["val_loss"])) + 1,
                trainable=sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    print(model.name, info, flush=True)
    model.save(output / (model.name + ".keras"))
    return info


def prepare(args, output):
    """Read or generate aligned contract and payment targets before splitting."""
    start = perf_counter()
    if args.csv:
        x, y = gamma.read_prices(args.csv)
        # The authors' CSV contains only total prices. Keep those as y and
        # generate additional deterministic targets for the survival model.
        # This differs from MC mode, where both fits use the same simulations.
        _, points, s = gamma.targets(x, "exact", None)
        source = "CSV prices and deterministic survival targets"
    elif args.cache:
        with np.load(args.cache, allow_pickle=False) as data:
            x, y, points, s = (data[k] for k in ("x", "y", "points", "s"))
        source = "cached " + args.labels
    else:
        print(f"Generating {args.labels} labels for {args.contracts:,} contracts", flush=True)
        x = gamma.contracts(args.contracts, SPLIT_SEED)
        y, points, s = gamma.targets(x, args.labels, np.random.default_rng(SPLIT_SEED + 1))
        source = args.labels
        if args.save_labels:
            np.savez(output / "labels.npz", x=x, y=y, points=points, s=s)
    # Mirror gamma.payments(). lengths maps a contract's group assignment to
    # its payment rows later. MC has N coupons plus one principal observation.
    separate = not args.csv and args.labels == "mc"
    lengths = x[:, 3].astype(int) + 1 if separate else np.maximum(1, x[:, 3].astype(int))
    if args.cache:
        # A shuffled or incompatible cache could silently pair probabilities
        # with the wrong bonds. Reconstruct both inputs and prices to check it.
        row, check, weight = gamma.payments(x, separate=separate)
        if (check.shape != points.shape or not np.allclose(check, points)
                or not np.allclose(y, np.bincount(row, weights=weight * s), rtol=1e-10)):
            raise ValueError("Cached targets do not match the selected label mode or contracts")
    if len(x) < 100 or not np.isfinite(y).all() or not np.isfinite(s).all():
        raise ValueError("Need at least 100 contracts and finite training labels")
    print(f"{len(x)} contracts, {len(s)} survival labels from {source}", flush=True)
    return x, y, points, s, lengths, source, perf_counter() - start


def train(args, output):
    """Fit both networks and return only held-out contracts for evaluation."""
    x, y, points, s, lengths, source, seconds = prepare(args, output)
    # tr is the entire development set. For 600,000 bonds, this produces
    # 480,000 development and 120,000 test rows. Keras then uses 384,000
    # rows for updates and 96,000 for validation (64% / 16% / 20% overall).
    tr, test = train_test_split(np.arange(len(x)), test_size=0.2, random_state=SPLIT_SEED)
    cut = int(0.8 * len(tr))  # Keras takes the last 20% before epoch shuffling.
    # Follow the authors' preprocessing order. Validation rows contribute
    # to the feature mean and scale. The held-out test rows never do.
    scaler = StandardScaler().fit(x[tr])
    np.savez(output / "split.npz", mean=scaler.mean_, scale=scaler.scale_,
             train=tr[:cut], validation=tr[cut:], test=test)
    keras.utils.set_random_seed(args.seed)
    direct = price_network()
    info = dict(source=source, data_seconds=seconds, contracts=len(x), seed=args.seed,
                epochs_limit=args.epochs, survival_limit=args.survival_epochs,
                train=cut, validation=len(tr) - cut, test=len(test),
                tf=tf.__version__, keras=keras.__version__, numpy=np.__version__)
    info["price_5d"] = fit(direct, scaler.transform(x[tr]), y[tr], args.epochs, output)

    # Assign each parent bond a group (0 fit, 1 validation, 2 test).
    # Example with group=[0, 2, 1] and lengths=[2, 1, 3] gives
    # which=[0, 0, 2, 1, 1, 1]. All payments from a bond stay together.
    # The payment rows remain in the original contract order from prepare().
    group = np.full(len(x), 2, dtype=np.int8)
    group[tr[:cut]], group[tr[cut:]] = 0, 1
    which = np.repeat(group, lengths)
    train_mask, valid_mask = which == 0, which == 1
    info["training_payments"] = int(train_mask.sum())
    # Reset before building the second model so its initialization does not
    # depend on the number of epochs the first model happened to complete.
    keras.utils.set_random_seed(args.seed)
    survival = survival_network()
    info["survival_2d"] = fit(survival, points[train_mask], s[train_mask],
                              args.survival_epochs, output,
                              validation=(points[valid_mask], s[valid_mask]))
    return x[test], y[test], scaler, direct, survival, info


def predictors(mean, scale, direct, survival):
    """Wrap both networks so either accepts raw contracts and returns prices."""
    def infer(network, inputs):
        # training=False disables dropout and uses stored batch statistics.
        # Bounded batches limit memory. ravel converts (P, 1) to (P,), so
        # multiplication by P cash-flow weights stays elementwise.
        return np.concatenate([
            network(inputs[i:i + 8192].astype("float32"), training=False).numpy().ravel()
            for i in range(0, len(inputs), 8192)
        ]).astype(float)

    def price_5d(x):
        # Reuse the saved StandardScaler parameters, even for shocked inputs.
        return infer(direct, (x - mean) / scale)

    def survival_2d(x):
        # gamma.price builds payment features, calls this NN for survival,
        # then discounts and adds payments within each parent bond.
        return gamma.price(x, lambda p: infer(survival, p))

    return {"Price NN": price_5d, "Survival NN": survival_2d}


def statistics(values, target):
    """Return bias, MAE, MSE, RMSE, 95th and 99th percentiles of AE, and max AE."""
    error = values - target
    if not np.isfinite(error).all():
        raise ArithmeticError("Predictions or targets are nonfinite")
    ae = np.abs(error)
    return (np.mean(error), np.mean(ae), np.mean(error**2), np.sqrt(np.mean(error**2)),
            *np.quantile(ae, [0.95, 0.99]), np.max(ae))


def elapsed_ms(fn, x):
    """Measure the median time of a whole batch after one untimed warm-up."""
    fn(x)
    samples = []
    for _ in range(15):
        start = perf_counter()
        fn(x)
        samples.append(1000 * (perf_counter() - start))
    return np.median(samples)


def evaluate(x, y, models, info, output):
    """Score the same held-out contracts against both structural prices and labels."""
    # gamma.price defaults to deterministic Gamma survival. Even for MC labels,
    # this reference lets us measure approximation error without sampling noise.
    reference = gamma.price(x)
    estimates = {name: fn(x) for name, fn in models.items()}
    with (output / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*gamma.FEATURES, "label", "deterministic", "price_5d", "survival_2d"])
        writer.writerows(zip(*x.T, y, reference, *estimates.values()))

    text = ["# Gamma CAT bond neural network comparison", "",
            f"Data source is {info['source']}. All prices are per unit of face value. "
            f"The {info['contracts']:,} contracts split into {info['train']:,} for fitting, "
            f"{info['validation']:,} for early stopping and {len(x):,} for testing. "
            f"The survival model fits {info['training_payments']:,} cash-flow observations. "
            f"The split seed is 125 and the network seed is {info['seed']}.",
            ""]
    if info["contracts"] != 600000 or info.get("epochs_limit", 1000) != 1000:
        text += ["**Reduced pilot.** The five-input model has "
                 f"{(info['train'] + 511) // 512} optimizer steps per epoch versus 750 "
                 "in the paper. The published learning rate and early stopping can leave "
                 "it undertrained here. This run cannot establish superiority over the "
                 "published model.", ""]
    if "CSV" in info["source"]:
        text += ["The CSV supplies prices only. The survival model uses extra deterministic "
                 "probabilities. These two supervision budgets differ.", ""]
    text += ["## Training", "",
             "| Network | Trainable parameters | Epochs run | Best epoch | Fit seconds |",
             "|---|---:|---:|---:|---:|"]
    for key in ("price_5d", "survival_2d"):
        h = info[key]
        text.append(f"| {key} | {h['trainable']:,} | {h['epochs']} | {h['best_epoch']} "
                    f"| {h['seconds']:.2f} |")
    text += ["", f"Data preparation took {info['data_seconds']:.2f} s. "
             "Cached runs exclude initial label generation."]
    if "label_generation_seconds" in info:
        text.append(f"Initial label generation took {info['label_generation_seconds']:.2f} s.")
    if "survival_cv" in info:
        text += ["", "## Survival model selection", "",
                 "Each fold restores the epoch with lowest validation survival MSE and "
                 "scores bond prices on the same validation contracts. Selection minimizes "
                 "mean validation price MSE across folds. The direct network uses "
                 "the authors' selected architecture. Both final fits use exact labels. "
                 "The survival model receives additional payment-level targets.",
                 "", "| Hidden units | Adam rate | Folds | Price MSE | Price MAE | Total fit seconds |",
                 "|---|---:|---:|---:|---:|---:|"]
        for row in info["survival_cv"]:
            seconds = sum(fold["seconds"] for fold in row["folds"])
            text.append(f"| {tuple(row.get('widths', [32]))} | {row['rate']} | "
                        f"{len(row['folds'])} | {row['price_mse']:.6g} "
                        f"| {row['price_mae']:.6g} | {seconds:.2f} |")
        selected = info['survival_2d']
        text += ["", f"Selected hidden units {tuple(selected.get('widths', [32]))} "
                 f"with Adam learning rate {selected['rate']}."]
    text += ["", "## Held-out prices", "",
             "Bias is prediction minus target. The deterministic target isolates model "
             "error. The training-label convention also includes MC noise when applicable.", "",
             "| Target | Predictor | Bias | MAE | MSE | RMSE | P95 AE | P99 AE | Max AE |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    targets = [("Deterministic", reference)]
    if not np.array_equal(reference, y):
        targets.append(("Label", y))
    for target_name, target in targets:
        for name, prediction in estimates.items():
            vals = statistics(prediction, target)
            text.append(f"| {target_name} | {name} | " + " | ".join(f"{v:.6g}" for v in vals) + " |")
    # Subtract errors within each contract. Negative entries favor survival.
    # Averaging the differences measures magnitude, while averaging the Boolean
    # expression paired < 0 gives the fraction of contracts it wins.
    paired = np.abs(estimates["Survival NN"] - reference) - np.abs(estimates["Price NN"] - reference)
    text += ["", f"Mean paired absolute-error difference (survival minus price) is "
             f"{paired.mean():+.6g}. Survival has smaller absolute error on "
             f"{np.mean(paired < 0):.1%} of test contracts. "
             f"Label MAE against deterministic prices is {np.mean(abs(y - reference)):.6g}.",
             "", "## Boundary subsets from Appendix D.1", "",
             "| Subset | Contracts | Price NN MAE | Survival NN MAE |", "|---|---:|---:|---:|"]
    for name, column, lo, hi in [("Rate", 0, 0, .08), ("Intensity", 1, 30, 40),
                                 ("Threshold", 2, 7e9, 13e9), ("Maturity", 4, .25, 2),
                                 ("Coupon count", 3, 0, 12)]:
        # Convert each feature to its position in the training range. The
        # outer 5% on each side selects only 0 and 12 for discrete N. A bond
        # may appear in several boundary subsets, so their counts can overlap.
        u = (x[:, column] - lo) / (hi - lo)
        mask = (u <= .05) | (u >= .95)
        if mask.any():
            maes = [np.mean(abs(v[mask] - reference[mask])) for v in estimates.values()]
            text.append(f"| {name} | {mask.sum()} | {maes[0]:.6g} | {maes[1]:.6g} |")

    # Pair the new predictions with actual published outputs on the only five
    # benchmark inputs for which Table 2 supplies the authors' Gamma NN prices.
    bench = np.array([[.03, 35, 9e9, n, t] for n, t in [(0,1), (2,1), (4,1), (8,2), (12,2)]])
    published = [.9533, 1.0533, 1.1510, .3823, .5310]
    text += ["", "## Table 2 contracts", "",
             "The published NN column contains rounded values from the paper. "
             "The last two columns use the networks fitted in this run.", "",
             "| N | T (years) | Deterministic | Published NN | Price NN | Survival NN |",
             "|---:|---:|---:|---:|---:|---:|"]
    for row, ref, paper, direct, structured in zip(
            bench, gamma.price(bench), published, *(fn(bench) for fn in models.values())):
        text.append(f"| {int(row[3])} | {int(row[4])} | {ref:.7f} | {paper:.4f} "
                    f"| {direct:.7f} | {structured:.7f} |")

    errors = [np.mean(abs(np.asarray(v) - gamma.price(bench)))
              for v in [published, *(fn(bench) for fn in models.values())]]
    text += ["", f"On these five cases only, MAE against the deterministic prices is "
             f"{errors[0]:.6g} for the rounded published NN, {errors[1]:.6g} for the "
             f"retrained price NN and {errors[2]:.6g} for the survival NN.",
             "", "## Price changes on held-out contracts", "",
             "Each shock increases one input. Rows that would leave the training domain "
             "are omitted. MAE compares signed changes to the deterministic change. "
             "A violation reverses the expected direction by more than 1e-7 per unit face.",
             "", "| Shock | Contracts | Model | Change MAE | Direction violations |",
             "|---|---:|---|---:|---:|"]
    for col, shock, upper, direction, name in [
        (0, 0.0001, 0.08, -1, "Rate +1 bp"), (1, 1, 40, -1, "Intensity +1/year"),
        (2, 1e8, 13e9, 1, "Threshold +100 million"),
    ]:
        keep = x[:, col] + shock <= upper
        if not keep.any():
            continue
        moved = x[keep].copy()
        moved[:, col] += shock
        # Compare signed price changes for identical shocks. These are finite
        # differences in price units, with no division by the shock size.
        # direction=-1 expects a price fall (rate or intensity up), and +1
        # expects a rise (threshold up). A small tolerance absorbs roundoff.
        truth = gamma.price(moved) - reference[keep]
        for key, fn in models.items():
            delta = fn(moved) - estimates[key][keep]
            text.append(f"| {name} | {len(moved)} | {key} | {np.mean(abs(delta-truth)):.6g} "
                        f"| {np.mean(direction * delta < -1e-7):.3%} |")

    text += ["", "## End-to-end inference", "",
             "Each entry is median milliseconds per warm batch over 15 calls on this "
             "machine, including feature preparation and any cash-flow aggregation. "
             "The deterministic formula uses float64 and the networks use float32.", "",
             "| Method | 1 contract | " + str(min(len(x), 1000)) + " contracts |",
             "|---|---:|---:|"]
    for name, fn in {"Deterministic": gamma.price, **models}.items():
        text.append(f"| {name} | {elapsed_ms(fn, x[:1]):.3f} | {elapsed_ms(fn, x[:1000]):.3f} |")
    report = "\n".join(text) + "\n"
    (output / "comparison.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--csv", type=Path, help="authors' CAT_price_gamma.csv, face 1000")
    data.add_argument("--cache", type=Path, help="labels.npz from a previous run")
    data.add_argument("--contracts", type=int, default=16384, help="600000 for the paper size")
    data.add_argument("--evaluate", type=Path, help="re-evaluate a saved run without training")
    parser.add_argument("--labels", choices=["mc", "exact"], default="mc")
    parser.add_argument("--seed", type=int, default=125, help="network seed, split remains fixed")
    parser.add_argument("--epochs", type=int, default=1000, help="price NN epoch limit")
    parser.add_argument("--survival-epochs", type=int, default=200)
    parser.add_argument("--save-labels", action="store_true", help="cache generated labels")
    parser.add_argument("--output", type=Path, help="new run directory under CAT_bonds_research")
    args = parser.parse_args()
    if args.contracts < 100 or min(args.epochs, args.survival_epochs) < 1:
        parser.error("Use at least 100 contracts and positive epoch limits")
    if args.save_labels and (args.cache or args.csv or args.evaluate):
        parser.error("--save-labels is for freshly generated data only")
    tf.config.experimental.enable_op_determinism()
    if args.evaluate:
        # The saved scaler and weights are a pair. Loading the original holdout
        # also avoids resampling MC labels or changing which contracts are tested.
        output = ROOT / args.evaluate
        info = json.loads((output / "training.json").read_text(encoding="utf-8"))
        with np.load(output / "heldout.npz") as data:
            x, y = data["x"], data["y"]
        with np.load(output / "split.npz") as data:
            mean, scale = data["mean"], data["scale"]
        direct, survival = [keras.models.load_model(output / (key + ".keras"), compile=False)
                            for key in ("price_5d", "survival_2d")]
    else:
        output = ROOT / (args.output or datetime.now().strftime("gamma_nn_%Y%m%d_%H%M%S"))
        output.mkdir(parents=True, exist_ok=False)
        print("Writing results to", output, flush=True)
        x, y, scaler, direct, survival, info = train(args, output)
        mean, scale = scaler.mean_, scaler.scale_
        (output / "training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        np.savez(output / "heldout.npz", x=x, y=y)
    evaluate(x, y, predictors(mean, scale, direct, survival), info, output)


if __name__ == "__main__":
    main()
