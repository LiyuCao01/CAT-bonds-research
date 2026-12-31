"""Compare the five Gamma rows of Sester & Xu (arXiv:2509.25899v2), Table 2.

Run with Python, NumPy and SciPy. Example from the workspace root:
    python CAT_bonds_research/gamma_exact_vs_mc_prices.py --save

Defaults retain 5,000 paths per trigger estimate (Table D.5) but use 64
independent prices per contract. Use --repeats 1000 for the paper's run count.
The paper's Algorithm 4 and CAT_price_gamma.ipynb determine the MC/IS switch.
Computational_efficiency_gamma.ipynb sets 10,000 paths instead of Table D.5's
5,000. Its coupon convention and separate principal simulation agree with the
pricing notebook. Batching changes RNG order, so this reproduces the estimator
and its sampling distribution, not the authors' exact sequence of draws.
"""

import argparse
from math import exp, expm1, log, log1p, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import gammainc
from scipy.stats import ncx2, poisson, t as student_t


# N coupons, T in years, published normalized MC price (four decimal places).
CASES = [(0, 1, 0.9563), (2, 1, 1.0533), (4, 1, 1.1518),
         (8, 2, 0.3783), (12, 2, 0.5331)]
LAM, D, BETA = 35.0, 9e9, 163_500_000.0  # Gamma shape k = 1 throughout
R0, KAPPA, THETA, SIGMA = 0.03, 0.2, 0.03, 0.02
COUPON = 0.05  # per payment, in units of face value
PATHS = 5_000
BATCH = 1_000
# PATHS sets the statistical precision of one trigger estimate. BATCH limits
# memory by processing that estimate in chunks. The --repeats option controls
# how many independent whole-bond prices enter the confidence interval.


def discount(u):
    """Time-zero Vasicek discount factor for a payment in u years."""
    # Z(0,u) = A(0,u) * exp(-R0 * B(0,u)). Using expm1 avoids subtracting
    # two nearly equal numbers when B = (1 - exp(-KAPPA*u)) / KAPPA is small.
    b = -expm1(-KAPPA * u) / KAPPA
    log_a = (THETA - SIGMA**2 / (2 * KAPPA**2)) * (b - u)
    log_a -= SIGMA**2 * b**2 / (4 * KAPPA)
    return exp(log_a - R0 * b)


def cashflows(n, maturity):
    """Separate the last coupon and principal, even though the dates coincide."""
    # cashflows(2, 1) yields (0.5, 0.05), (1, 0.05), (1, 1.0).
    # For n=0 the loop never runs and only the principal is paid.
    for i in range(1, n + 1):
        yield i * maturity / n, COUPON
    yield maturity, 1.0


def deterministic_survival(u):
    """Check the k=1 noncentral chi-square formula against the Gamma mixture."""
    # m is the expected event count. z is the threshold in mean severity units.
    # In the chi-square representation the evaluation point is 2m and the
    # noncentrality is 2z. See Distribution_Relationships_Recap.md.
    m, z = LAM * u, D / BETA
    value = ncx2.sf(2 * m, df=2, nc=2 * z)

    # Independent calculation by conditioning on M, the number of events.
    # Given M=n>0, total loss / BETA follows Gamma(shape=n, scale=1).
    # Both arrays have 180 entries. The @ operator takes their dot product,
    # summing P(M=n) * P(loss < D | M=n) over n=1,...,180.
    # At n=0 survival is certain, so add P(M=0)=exp(-m) separately.
    counts = np.arange(1, 181)
    mixture = exp(-m) + poisson.pmf(counts, m) @ gammainc(counts, z)

    # Each conditional CDF is at most 1, so the omitted survival probability
    # cannot exceed P(M>180). The first check bounds truncation at 1e-14.
    # The second allows 1e-12 absolute disagreement for numerical roundoff.
    # rtol=0 keeps the tolerance fixed across the entire probability range.
    if poisson.sf(counts[-1], m) > 1e-14 or not np.isclose(
        value, mixture, rtol=0, atol=1e-12
    ):
        raise ArithmeticError(f"Check Gamma survival at t={u}: {value} vs {mixture}")
    return float(value)


def simulate_losses(rng, counts, scale):
    """Return one total loss in dollars per path, preserving the order of counts.

    For counts = [3, 0, 2, 1, 0], suppose the six individual Gamma draws are
    [10, 20, 15, 30, 25, 40]. The three nonempty paths use slices [0:3],
    [3:5] and [5:6]. Their sums are 45, 55 and 40. The two empty paths
    retain their initial zeros, giving [45, 0, 55, 40, 0].
    """
    # Store only actual events for this batch. Skipping empty groups prevents
    # repeated reduceat indices from incorrectly assigning a loss to a zero count.
    losses = np.zeros(len(counts))
    active = counts > 0
    # Cumulative counts give exclusive ends [3, 5, 6]. An all-zero batch has
    # no ends, so the guard also prevents indexing an empty array with [-1].
    ends = np.cumsum(counts[active], dtype=np.int64)
    if ends.size:
        draws = rng.gamma(shape=1.0, scale=scale, size=ends[-1])
        # np.r_ prepends 0 to all but the final end, producing starts [0, 3, 5].
        # reduceat sums from each start to the next, then to the array end.
        losses[active] = np.add.reduceat(draws, np.r_[0, ends[:-1]])
    return losses


def mc_trigger(rng, u):
    """Algorithms 1, 2 and 4. Return the mean weighted trigger indicator."""
    m = LAM * u
    # For k=1 the original expected loss is m*BETA. Apply importance sampling
    # only below D. The choice is made separately at every payment horizon.
    use_is = m * BETA < D
    if use_is:
        # a tilts frequency and b tilts severity. Both means increase by
        # exp(a), so tilted_m * scale = m * BETA * exp(2*a) = D.
        a = 0.5 * log(D / (m * BETA))
        tilted_m = m * exp(a)
        b = 1 / BETA - tilted_m / D
        scale = 1 / (1 / BETA - b)
    else:
        tilted_m, scale = m, BETA

    total = 0.0
    for start in range(0, PATHS, BATCH):
        counts = rng.poisson(tilted_m, size=min(BATCH, PATHS - start))
        losses = simulate_losses(rng, counts, scale)
        hit = losses >= D
        if use_is:
            # Undo the change of measure with R_poi * R_gamma. Add their
            # logarithms before exponentiating to avoid large intermediate
            # products. log1p(-BETA*b) computes log(1-BETA*b) accurately.
            log_r_poi = m * expm1(a) - a * counts[hit]
            log_r_gamma = -counts[hit] * log1p(-BETA * b) - b * losses[hit]
            total += np.exp(log_r_poi + log_r_gamma).sum()
        else:
            total += np.count_nonzero(hit)
    # Non-hits contribute zero but remain in the denominator. This estimates
    # E_tilt[1{L >= D} * R] with a fixed number of paths.
    return total / PATHS


def compare(n, maturity, repeats, rng):
    """Return the reference price and a vector of independent MC valuations."""
    # Each pv is the value of a guaranteed payment. Multiply by its survival
    # probability for the CAT bond. mc_trigger returns the complementary tail.
    payments = [(u, amount * discount(u)) for u, amount in cashflows(n, maturity)]
    direct = sum(pv * deterministic_survival(u) for u, pv in payments)
    # Each coupon and the principal use independent simulations, as in Algorithm 4.
    prices = np.empty(repeats)
    for r in range(repeats):
        prices[r] = sum(pv * (1 - mc_trigger(rng, u)) for u, pv in payments)
    return direct, prices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=64, help="prices per case (default 64)")
    parser.add_argument("--seed", type=int, default=125, help="NumPy seed from Table D.5")
    parser.add_argument("--save", action="store_true", help="write Markdown beside this script")
    args = parser.parse_args()
    if args.repeats < 2 or not 0 <= args.seed < 2**32:
        parser.error("Use at least 2 repeats and a seed in [0, 2**32).")
    rng = np.random.RandomState(args.seed)  # same RNG family as np.random.seed
    start = perf_counter()
    # Bonferroni shares a 5% error budget across five two-sided intervals.
    # Each interval gets 1%, split into 0.5% per tail. With 64 repetitions
    # ppf therefore gives the 0.995 quantile of Student t with 63 df.
    # The union bound needs no independence between the five scenarios.
    critical = student_t.ppf(1 - 0.05 / (2 * len(CASES)), df=args.repeats - 1)
    lines = [
        "# Gamma CAT-bond price comparison",
        "",
        f"Each row uses {args.repeats:,} independent prices, {PATHS:,} paths per "
        f"cash flow and NumPy seed {args.seed} set once for the entire run. "
        "Prices are per unit of face value. N counts coupons and T is in years.",
        "",
        "| N | T | Table 2 MC | Deterministic | New MC mean | Mean minus direct | "
        "95% simultaneous interval for difference | Single-price RMSE |",
        "|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    for n, maturity, published in CASES:
        direct, prices = compare(n, maturity, args.repeats, rng)
        # The published number is rounded. Use the full deterministic value
        # as the reference for the mean difference and all individual errors.
        diff = prices.mean() - direct
        # ddof=1 divides the sample variance by repeats-1. Dividing its square
        # root by sqrt(repeats) gives the standard error of the MEAN price.
        # An interval containing zero alone does not establish equivalence.
        margin = critical * prices.std(ddof=1) / sqrt(args.repeats)
        # RMSE describes one complete valuation, so it has no further
        # division by sqrt(repeats). It includes both variation and bias.
        rmse = sqrt(np.mean((prices - direct) ** 2))
        lines.append(
            f"| {n} | {maturity} | {published:.4f} | {direct:.8f} | {prices.mean():.8f} "
            f"| {diff:+.8f} | [{diff - margin:+.8f}, {diff + margin:+.8f}] | {rmse:.8f} |"
        )
    lines += [
        "",
        "The intervals use the variation across independent prices and a Student t "
        "critical value with a Bonferroni adjustment across five cases. Coverage is "
        "approximate. An interval containing zero is consistent with sampling noise. "
        "Its width shows the uncertainty remaining in the mean difference. "
        "Single-price RMSE measures the typical error of one 5,000-path valuation.",
        "",
        "The [paper](https://arxiv.org/abs/2509.25899v2) reports rounded averages "
        "over 1,000 valuations in Table 2. This run uses Table D.5's path count, "
        "Algorithm 2's half-log tilt when expected losses are below the threshold, "
        "and plain MC otherwise, following Algorithm 4. The final coupon and "
        "principal use separate draws. Batching changes the random draw order.",
        "",
        "Each deterministic survival probability passed a separate Poisson–Gamma "
        "mixture check to within 1e-12 in absolute probability.",
        "",
        f"Comparison time was {perf_counter() - start:.2f} seconds excluding imports.",
    ]
    report = '\n'.join(lines) + '\n'
    print(report)
    if args.save:
        Path(__file__).with_suffix(".md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
