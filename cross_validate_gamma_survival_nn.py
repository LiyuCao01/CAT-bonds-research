"""Cross-validate the Gamma survival network and compare it with the direct price network.

The default action prepares or verifies exact Gamma labels and contract splits.

Use --run --jobs 2 for two concurrent CV fits followed by final fitting.
Completed jobs are reused. Each fit has its own Python process so TensorFlow
releases the previous job's memory before the next one begins.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import gammainc
from scipy.stats import poisson
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

import gamma_contracts_to_labels as gamma

ROOT = Path(__file__).resolve().parent / "gamma_formal_600k"
SIZE, SEED = 600_000, 125
RATES = (0.001, 0.003)
ARCHITECTURES = ((16,), (32,), (32, 16))
FOLDS = 5
PRICE_LIMIT, SURVIVAL_LIMIT = 1000, 200


def write_json(path, data):
    # A job is complete only when this marker exists. An interrupted write
    # leaves a temporary file and the next run repeats the unfinished job.
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split(size):
    dev, test = train_test_split(np.arange(size), test_size=0.2, random_state=SEED)
    # KFold returns positions *in dev*. Map them back to the original rows.
    fold = np.full(size, -1, dtype=np.int8)
    for i, (_, outer) in enumerate(KFold(FOLDS, shuffle=True, random_state=SEED).split(dev)):
        fold[dev[outer]] = i
    return dev, test, fold


def lengths(x):
    # Principal and the last coupon share the same probability. A zero-coupon
    # contract still contributes one observation for principal at maturity.
    return np.maximum(1, x[:, 3].astype(int))


def prepare():
    """Generate, or independently reconstruct and check, the complete cache."""
    ROOT.mkdir(exist_ok=True)
    labels = ROOT / "labels.npz"
    indices = ROOT / "contracts_split.npz"
    start = perf_counter()
    x = gamma.contracts(SIZE, SEED)
    counts = lengths(x)
    n = int(counts.sum())
    y, p, s = np.empty(SIZE), np.empty((n, 2)), np.empty(n)
    offset = 0
    for i in range(0, SIZE, 20_000):
        block = slice(i, i + 20_000)
        prices, points, probabilities = gamma.targets(x[block], "exact", None)
        end = offset + len(points)
        y[block], p[offset:end], s[offset:end] = prices, points, probabilities
        offset = end
    seconds = perf_counter() - start
    if offset != n or not np.isfinite(y).all() or not ((0 <= s) & (s <= 1)).all():
        raise ArithmeticError("Invalid prices or probabilities")

    # Cross-check a sample using the Poisson mixture, independently of ncx2.
    sample = np.random.default_rng(85).choice(n, 2048, replace=False)
    m, z = p[sample].T
    k = np.arange(1, 181)
    mixture = np.exp(-m) + (poisson.pmf(k, m[:, None]) * gammainc(k, z[:, None])).sum(axis=1)
    error = float(np.max(abs(mixture - s[sample])))
    if not error < 1e-12 or poisson.sf(k[-1], m.max()) > 1e-14:
        raise ArithmeticError("Check the Poisson mixture or its truncation")

    dev, test, fold = split(SIZE)
    cut = int(0.8 * len(dev))
    for file, arrays in [(labels, dict(x=x, y=y, points=p, s=s)),
                         (indices, dict(dev=dev, test=test, fold=fold))]:
        if file.exists():
            with np.load(file, allow_pickle=False) as cached:
                for key, expected in arrays.items():
                    if not np.array_equal(cached[key], expected):
                        raise ValueError(f"{file} differs from the fixed design in {key}")
        else:
            np.savez(file, **arrays)
    if not (ROOT / "labels.json").exists():
        write_json(ROOT / "labels.json", dict(
            contracts=SIZE, payments=n, generation_s=seconds, bytes=labels.stat().st_size,
            seed=SEED, source="exact", mixture_max_error_2048=error,
            cv_train_payments=[int(counts[(fold >= 0) & (fold != i)].sum()) for i in range(FOLDS)],
            cv_val_payments=[int(counts[fold == i].sum()) for i in range(FOLDS)],
            final_train_payments=int(counts[dev[:cut]].sum()),
            final_val_payments=int(counts[dev[cut:]].sum()), test_payments=int(counts[test].sum())))
    print(f"Verified {len(x):,} exact prices, {n:,} survival labels and all split indices. "
          f"Max sampled mixture error {error:.3g}.", flush=True)


def groups(dev, fold, outer):
    # In CV, use the same validation contracts to choose the epoch and
    # score the restored model. Restrict both groups to development rows.
    if outer is not None:
        held_out = fold[dev] == outer
        return dev[~held_out], dev[held_out]
    # Final fits use the authors' 80/20 split of the development set.
    cut = int(0.8 * len(dev))
    return dev[:cut], dev[cut:]


def worker(out, kind, rate, outer, widths, *, survival_limit=SURVIVAL_LIMIT):
    """One fresh TensorFlow process per fold or final model."""
    import gamma_price_vs_survival_nns as nn

    nn.tf.config.experimental.enable_op_determinism()
    nn.keras.utils.set_random_seed(SEED)
    out.mkdir(exist_ok=True, parents=True)
    with np.load(ROOT / "contracts_split.npz") as data:
        dev, test, fold = data["dev"], data["test"], data["fold"]
    train, valid = groups(dev, fold, outer)
    with np.load(ROOT / "labels.npz") as data:
        x, y = data["x"], data["y"]
        if kind == "price":
            # Reproduce the authors' preprocessing order for the fixed baseline.
            scaler = StandardScaler().fit(x[dev])
            np.savez(out / "split.npz", mean=scaler.mean_, scale=scaler.scale_,
                     train=train, validation=valid, test=test)
            result = nn.fit(nn.price_network(), scaler.transform(x[dev]), y[dev], PRICE_LIMIT, out)
        else:
            # Map the split to payment rows only AFTER splitting contracts.
            # -1 excludes the final test contracts from model.fit().
            tags = np.full(len(x), -1, dtype=np.int8)
            tags[train], tags[valid] = 0, 1
            group = np.repeat(tags, lengths(x))
            p, s = data["points"], data["s"]
            model = nn.survival_network(learning_rate=rate, widths=widths)
            result = nn.fit(model, p[group == 0], s[group == 0], survival_limit, out,
                            validation=(p[group == 1], s[group == 1]))
            result.update(rate=rate, widths=widths, fold=outer,
                          training_payments=int((group == 0).sum()))
            if outer is not None:
                # fit() restored the epoch with lowest payment-level survival
                # MSE. Rank rates by price MSE on those same validation bonds.
                predict = nn.predictors(None, None, None, model)["Survival NN"]
                errors = predict(x[valid]) - y[valid]
                result.update(price_mse=float(np.mean(errors**2)),
                              price_mae=float(np.mean(abs(errors))), scored=len(valid))
    result.update(train=len(train), validation=len(valid), tf=nn.tf.__version__,
                  keras=nn.keras.__version__, numpy=np.__version__)
    write_json(out / (kind + ".json"), result)


def job(kind, widths=(32,), rate=0.003, outer=None):
    out = location(widths, rate, outer)
    marker = out / (kind + ".json")
    model = out / ("price_5d.keras" if kind == "price" else "survival_2d.keras")
    if not (marker.exists() and model.exists()):
        print(f"Starting {out.name} {kind}", flush=True)
        args = [sys.executable, "-B", __file__, "--worker", kind, "--rate", str(rate),
                "--arch", str(ARCHITECTURES.index(widths))]
        env = os.environ.copy()
        if outer is not None:
            args.extend(["--outer", str(outer)])
            # Keep independent CPU fits from competing for every core.
            env.update(TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="1",
                       OPENBLAS_NUM_THREADS="1")
        out.mkdir(parents=True, exist_ok=True)
        with (out / (kind + ".log")).open("w") as log:
            subprocess.run(args, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    result = read_json(marker)
    if kind == "survival" and (result["widths"] != list(widths) or result["rate"] != rate
                               or result["fold"] != outer):
        raise ValueError(f"Saved configuration mismatch in {out}")
    print(f"Completed {out.name} {kind}, best epoch {result['best_epoch']}", flush=True)
    return result


def location(widths, rate, outer):
    if outer is None:
        return ROOT / "final"
    name = "x".join(map(str, widths))
    return ROOT / "cv" / f"units_{name}_lr_{rate}_fold_{outer}"


def run(seconds, jobs):
    # Threads only schedule child processes. Every model has its own TF
    # runtime, random seed, CSV history, output directory and stopping state.
    candidates = [(w, r) for w in ARCHITECTURES for r in RATES]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {(w, r): [pool.submit(job, "survival", w, r, i) for i in range(FOLDS)]
                   for w, r in candidates}
        rows_by_candidate = {key: [item.result() for item in tasks]
                             for key, tasks in futures.items()}
    # Equal-sized validation folds give each contract the same weight.
    scores = []
    for (widths, rate), rows in rows_by_candidate.items():
        scores.append(dict(widths=widths, rate=rate,
                           price_mse=float(np.mean([r["price_mse"] for r in rows])),
                           price_mae=float(np.mean([r["price_mae"] for r in rows])), folds=rows))
    best = min(scores, key=lambda row: row["price_mse"])
    widths, rate = best["widths"], best["rate"]
    write_json(ROOT / "selection.json", dict(selected_rate=rate, selected_widths=widths, scores=scores))
    out = location(widths, rate, None)
    direct = job("price")
    survival = job("survival", widths, rate)
    # The test labels are accessed for scoring only after selection and both fits.
    with np.load(out / "split.npz") as data:
        test = data["test"]
    with np.load(ROOT / "labels.npz") as data:
        np.savez(out / "heldout.npz", x=data["x"][test], y=data["y"][test])
    info = dict(source="exact Gamma (shape one)", contracts=SIZE, seed=SEED,
                epochs_limit=PRICE_LIMIT, survival_limit=SURVIVAL_LIMIT,
                data_seconds=seconds, label_generation_seconds=read_json(ROOT / "labels.json")["generation_s"],
                train=direct["train"], validation=direct["validation"], test=len(test),
                price_5d=direct, survival_2d=survival, training_payments=survival["training_payments"],
                survival_cv=scores, cv_jobs=jobs)
    write_json(out / "training.json", info)
    subprocess.run([sys.executable, "-B", str(ROOT.parent / "gamma_price_vs_survival_nns.py"),
                    "--evaluate", str(out)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="run or resume the full comparison")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1, help="simultaneous CV fits")
    parser.add_argument("--arch", type=int, choices=range(len(ARCHITECTURES)), default=1,
                        help=argparse.SUPPRESS)
    mode.add_argument("--worker", choices=["price", "survival"], help=argparse.SUPPRESS)
    parser.add_argument("--rate", type=float, choices=RATES, default=0.003, help=argparse.SUPPRESS)
    parser.add_argument("--outer", type=int, choices=range(FOLDS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        widths = ARCHITECTURES[args.arch]
        worker(location(widths, args.rate, args.outer), args.worker, args.rate, args.outer, widths)
        return
    start = perf_counter()
    prepare()
    if args.run:
        run(perf_counter() - start, args.jobs)


if __name__ == "__main__":
    main()
