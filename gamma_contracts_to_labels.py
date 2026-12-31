"""Shared contract and cash-flow data for the Gamma NN experiment.

Features are in the order used in the authors' Keras notebooks.
All prices are per unit face. Time is in years on the notebook's 360-day basis.

Read payments() first to see how a contract becomes several payment records.
During training, targets() produces a price per contract and a survival label
per payment. During inference, price() takes a survival function and sums the
discounted payments back into one price per contract.
"""

import numpy as np
from scipy.stats import ncx2


BETA = 163_500_000.0  # severity scale, shape fixed at 1
COUNTS = (0, 2, 3, 4, 6, 8, 10, 12)
PATHS = 5000
FEATURES = ("r", "lambda", "D", "N", "T")


def contracts(size, seed):
    """Table 1 independent marginals, with the notebook's uniform coupon counts."""
    # Each column has 'size' entries. Keep this order for the five-input NN.
    # D is in dollars, N counts coupons over the entire life of the contract,
    # and the last column converts sampled days to years before pricing.
    rng = np.random.default_rng(seed)
    return np.column_stack((
        rng.uniform(0, 0.08, size), rng.uniform(30, 40, size),
        rng.uniform(7e9, 13e9, size), rng.choice(COUNTS, size),
        rng.uniform(90, 720, size) / 360,
    ))


def read_prices(path):
    """Load the CAT_price_gamma.ipynb CSV in its original row order."""
    data = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8-sig",
                         deletechars="", excludelist=[], ndmin=1)
    for field, value in (("c", 0.05), ("kappa", 0.2), ("theta", 0.03), ("sigma", 0.02)):
        if not np.allclose(data[field], value):
            raise ValueError(f"Expected {field}={value} in the Gamma CSV")
    x = np.column_stack([data[name] for name in FEATURES])
    # The authors' CSV stores dollar prices for a face value of 1,000.
    # A price of 1,053.30 becomes a target of 1.05330. Coupons can push it above 1.
    y = data["Price"] / 1000
    if (not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isin(x[:, 3], COUNTS).all()
            or (x < [0, 30, 7e9, 0, 0.25]).any() or (x > [0.08, 40, 13e9, 12, 2]).any()
            or y.max() < 0.01):
        raise ValueError("Check Gamma CSV values, units and face value (1000)")
    return x, y


def payments(x, separate=False):
    """Expand B contracts into P payment records, grouped by parent contract.

    x has shape (B, 5). Each row holds (r0, lambda, D, N, T) in that order.
    For a one-year bond paying two coupons, the (year, amount) pairs are
        separate=False    (0.5, 0.05), (1, 1.05)
        separate=True     (0.5, 0.05), (1, 0.05), (1, 1.00)
    Algorithm 4 uses separate MC estimates for the final coupon and principal.
    A deterministic function or a fitted NN can reuse one prediction at maturity.

    The returned arrays share the same payment index p.
        row[p]       Index of the contract receiving payment p, shape (P,)
        points[p]    (lambda * u, D / BETA) at its date u, array shape (P, 2)
        weight[p]    Amount per unit face times discount, shape (P,)
    The expected value of payment p is weight[p] times its survival probability.
    """
    r, lam, d, n, maturity = x.T
    n = n.astype(np.int64)

    # Follow three contracts with N = [2, 0, 3] and separate=False.
    # The zero-coupon bond still needs a principal payment, so lengths = [2, 1, 3].
    lengths = n + 1 if separate else np.maximum(1, n)
    # row = [0, 0, 1, 2, 2, 2]. Indexing any contract vector by row broadcasts
    # the right contract's terms to every payment belonging to it.
    row = np.repeat(np.arange(len(x)), lengths)
    # end = [2, 3, 6] contains exclusive end positions. Subtracting lengths
    # gives the starts [0, 2, 3]. Look up each start and subtract it from the
    # global position to restart the payment counter at 1 for every bond.
    end = np.cumsum(lengths)
    j = np.arange(len(row)) - (end - lengths)[row] + 1
    # j = [1, 2, 1, 1, 2, 3]. The last record always pays principal at T.
    # Earlier coupons occur at j*T/N. np.where evaluates both branches, so
    # max(N, 1) also protects zero-coupon rows from division by zero.
    last = j == lengths[row]
    u = np.where(last, maturity[row], maturity[row] * j / np.maximum(n[row], 1))
    # True contributes 1 and False contributes 0. Only records j <= N earn
    # a coupon. The example gives [0.05, 1.05, 1.00, 0.05, 0.05, 1.05].
    # With separate=True the principal record has j=N+1 and earns no coupon.
    amount = last.astype(float) + 0.05 * (j <= n[row])

    # Vasicek discount Z(0,u) = A(0,u) * exp(-r0 * B(0,u)).
    # expm1(x) evaluates exp(x)-1 accurately for short horizons. Here b is
    # B(0,u), and log_z is log(discount), distinct from the loss input z=D/BETA.
    b = -np.expm1(-0.2 * u) / 0.2
    log_z = (0.03 - 0.02**2 / (2 * 0.2**2)) * (b - u)
    log_z -= 0.02**2 * b**2 / (4 * 0.2) + r[row] * b
    return row, np.column_stack((lam[row] * u, d[row] / BETA)), amount * np.exp(log_z)


def exact(points):
    """Return one survival probability per (m, z) row, for Gamma shape k=1."""
    # With exponential severities, survival equals P(Pois(m) <= Pois(z)) for
    # independent counts. This equals the upper tail of a noncentral chi-square
    # evaluated at 2m with 2 degrees of freedom and noncentrality 2z.
    # See Distribution_Relationships_Recap.md for the derivation.
    m, z = points.T
    return ncx2.sf(2 * m, df=2, nc=2 * z)


def price(x, survival=exact):
    """Turn a function mapping (P, 2) points to P probabilities into B prices."""
    row, points, weight = payments(x)
    # Weighted bincount adds contributions with the same parent index.
    # For row = [0, 0, 1, 2, 2, 2] and contributions [a, b, c, d, e, f],
    # the three prices are [a+b, c, d+e+f].
    return np.bincount(row, weights=weight * survival(points))


def mc_survival(points, rng):
    """Algorithms 1, 2, 4 with the exact conditional law for the sum of losses.

    In units of beta, tilted severities have scale exp(a). For M=n, sample
    Gamma(n, exp(a)) once instead of summing n exponentials. For k=1 the
    two count terms in log(R_poi * R_gamma) cancel. With a=0 the law is
    untilted and R=1. Independent draws for each coupon and principal.
    """
    result = np.empty(len(points))
    # Process at most 32 payments at once to bound the size of the path arrays.
    for i in range(0, len(points), 32):
        # For q payments, transpose (q, 2) to (2, q), then None adds an axis.
        # m and z each have shape (q, 1), so each row uses its own parameters
        # across all PATHS columns of the count and loss arrays.
        m, z = points[i:i + 32].T[:, :, None]
        # z > m means the threshold exceeds the expected loss. The half-log
        # tilt gives E_tilt[L/BETA] = (m*exp(a))*exp(a) = z. Otherwise a=0.
        a = np.maximum(0, 0.5 * np.log(z / m))
        n = rng.poisson(m * np.exp(a), size=(len(m), PATHS))
        # NumPy's Gamma sampler returns zero for shape 0, the empty sum.
        loss = rng.gamma(n, np.exp(a))
        # loss here is L/BETA. The two log likelihood ratios are
        #   Poisson    m*(exp(a)-1) - a*n
        #   Gamma      a*n + (exp(-a)-1)*loss
        # Their sum below matches mc_trigger() in gamma_exact_vs_mc_prices.py,
        # where individual losses are simulated in dollars.
        log_ratio = m * np.expm1(a) + np.expm1(-a) * loss
        # Exponentiate only on hits. Some very short dates have huge non-hit weights.
        contribution = np.exp(np.where(loss >= z, log_ratio, -np.inf))
        # exp(-inf)=0 on non-hits. Average over ALL paths within each payment
        # to estimate trigger probability, then take its complement.
        result[i:i + len(m)] = 1 - contribution.mean(axis=1)
    return result


def targets(x, source, rng):
    """Return y (B contract prices), points (P, 2) and s (P survival labels).

    With source='mc', two identical maturity inputs can have different labels
    because the coupon and principal use independent draws. With source='exact',
    one maturity record suffices and rng is unused.
    """
    row, points, weight = payments(x, separate=(source == "mc"))
    s = mc_survival(points, rng) if source == "mc" else exact(points)
    y = np.bincount(row, weights=weight * s)
    return y, points, s
