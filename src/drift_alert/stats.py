"""Dependency-light statistical primitives.

The numeric core is implemented on numpy + the standard library only. That
keeps installs small and makes the tool usable in locked-down environments,
while every formula below is the textbook one (references inline). Where a test
needs care with big samples, callers are expected to combine the p-value with
an effect size -- see :mod:`drift_alert.univariate`.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Special functions
# ---------------------------------------------------------------------------

_LANCZOS = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


def ln_gamma(x: float) -> float:
    """Natural log of the gamma function (Lanczos, g=7, n=9)."""
    if x < 0.5:
        return math.log(math.pi / math.sin(math.pi * x)) - ln_gamma(1.0 - x)
    x -= 1.0
    a = _LANCZOS[0]
    t = x + 7.5
    for i in range(1, 9):
        a += _LANCZOS[i] / (x + i)
    return 0.5 * math.log(2.0 * math.pi) + (x + 0.5) * math.log(t) - t + math.log(a)


def _gamma_series(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x) via series (x < a + 1)."""
    ap = a
    total = 1.0 / a
    delta = total
    for _ in range(2000):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * 1e-15:
            break
    return total * math.exp(-x + a * math.log(x) - ln_gamma(a))


def _gamma_cf(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x) via Lentz's continued fraction."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 2000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - ln_gamma(a)) * h


def gammainc_q(a: float, x: float) -> float:
    """Regularised upper incomplete gamma function Q(a, x) = 1 - P(a, x)."""
    if a <= 0 or x < 0:
        return float("nan")
    if x == 0:
        return 1.0
    if x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gamma_series(a, x)))
    return max(0.0, min(1.0, _gamma_cf(a, x)))


def chi2_sf(x: float, df: float) -> float:
    """Survival function of the chi-square distribution."""
    if not np.isfinite(x) or df <= 0 or x < 0:
        return float("nan")
    return gammainc_q(df / 2.0, x / 2.0)


def norm_sf(z: float) -> float:
    """Survival function of the standard normal distribution."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# ---------------------------------------------------------------------------
# Two-sample tests
# ---------------------------------------------------------------------------


def kolmogorov_sf(lam: float) -> float:
    """Kolmogorov distribution survival function Q(lambda).

    Uses the theta-function form for small lambda and the alternating series for
    large lambda; both are the standard limiting distributions (Massey 1951).
    """
    if not np.isfinite(lam) or lam <= 0:
        return 1.0
    if lam < 0.5:
        total = 0.0
        for k in range(1, 100):
            term = math.exp(-(((2 * k - 1) ** 2) * math.pi**2) / (8.0 * lam**2))
            total += term
            if term < 1e-17:
                break
        q = 1.0 - (math.sqrt(2.0 * math.pi) / lam) * total
        return max(0.0, min(1.0, q))
    total = 0.0
    for j in range(1, 200):
        term = ((-1) ** (j - 1)) * math.exp(-2.0 * j * j * lam * lam)
        total += term
        if abs(term) < 1e-17:
            break
    return max(0.0, min(1.0, 2.0 * total))


def ks_2samp(
    a: Sequence[float], b: Sequence[float], n_b_effective: int | None = None
) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov test.

    ``n_b_effective`` lets the caller compare a live sample against a *sketch*
    of the reference sample while keeping the reference sample size in the
    p-value calculation (the CDF approximation error is at most 1/len(b)).
    """
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    na, nb = a.size, b.size
    if na == 0 or nb == 0:
        return float("nan"), float("nan")
    merged = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, merged, side="right") / na
    cdf_b = np.searchsorted(b, merged, side="right") / nb
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    neff = float(n_b_effective if n_b_effective is not None else nb)
    if neff <= 0:
        return d, float("nan")
    en = math.sqrt(na * neff / (na + neff))
    lam = (en + 0.12 + 0.11 / en) * d  # Stephens' small-sample correction
    return d, kolmogorov_sf(lam)


def wasserstein_1d(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact 1-D Wasserstein (earth mover) distance between empirical CDFs.

    W1 = integral |F_a(x) - F_b(x)| dx, evaluated on the merged support.
    """
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return float("nan")
    support = np.unique(np.concatenate([a, b]))
    if support.size < 2:
        return 0.0
    fa = np.searchsorted(a, support, side="right") / a.size
    fb = np.searchsorted(b, support, side="right") / b.size
    widths = np.diff(support)
    return float(np.sum(np.abs((fa - fb)[:-1]) * widths))


# ---------------------------------------------------------------------------
# Distributions, divergence and effect sizes
# ---------------------------------------------------------------------------


def histogram_counts(values: Iterable[float], edges: np.ndarray) -> np.ndarray:
    """Count values into fixed edges, folding values outside the range into the ends."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.zeros(len(edges) - 1, dtype=float)
    clipped = np.clip(values, edges[0], edges[-1])
    counts, _ = np.histogram(clipped, bins=edges)
    return counts.astype(float)


def quantile_sketch(values: Iterable[float], points: int = 2001) -> np.ndarray:
    """Mid-quantile sketch: a compact, equal-weight summary of a distribution.

    Because the sketch uses levels (i + 0.5) / M, it is itself a representative
    sample of size M, which keeps downstream tests simple.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    probs = (np.arange(points, dtype=float) + 0.5) / points
    if values.size == 0:
        return np.full(points, np.nan)
    return np.quantile(values, probs)


def psi(ref_rates: np.ndarray, live_rates: np.ndarray, eps: float = 1e-4) -> float:
    """Population Stability Index: sum (live - ref) * ln(live / ref).

    Rule of thumb: < 0.10 stable, 0.10-0.25 moderate, > 0.25 major.
    """
    ref = np.asarray(ref_rates, dtype=float)
    live = np.asarray(live_rates, dtype=float)
    if ref.size == 0 or ref.size != live.size:
        return float("nan")
    ref = np.where(ref <= 0, eps, ref)
    live = np.where(live <= 0, eps, live)
    return float(np.sum((live - ref) * np.log(live / ref)))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (nats) between two discrete distributions."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.size == 0 or p.size != q.size:
        return float("nan")
    eps = 1e-12
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log(p / m)))
    kl_qm = float(np.sum(q * np.log(q / m)))
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def js_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Square root of Jensen-Shannon divergence (a bounded metric, in nats)."""
    return math.sqrt(js_divergence(p, q))


def cramers_v(chi2: float, n: float, rows: int, cols: int) -> float:
    """Cramer's V effect size for a contingency table (0 = independent)."""
    if n <= 0 or min(rows, cols) <= 1:
        return float("nan")
    return float(min(1.0, math.sqrt(max(0.0, chi2) / (n * (min(rows, cols) - 1)))))


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Standardised mean difference (b - a) using the pooled standard deviation."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float("nan")
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled = math.sqrt(((a.size - 1) * var_a + (b.size - 1) * var_b) / (a.size + b.size - 2))
    if pooled == 0:
        return 0.0 if np.mean(a) == np.mean(b) else float("nan")
    return float((np.mean(b) - np.mean(a)) / pooled)


def rankdata(x: Sequence[float]) -> np.ndarray:
    """Average ranks, ties handled as in scipy.stats.rankdata."""
    arr = np.asarray(x, dtype=float)
    _, inverse, counts = np.unique(arr, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts, dtype=float)
    starts = ends - counts + 1.0
    return ((starts + ends) / 2.0)[inverse]


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation with average ranks for ties."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    ra = rankdata(a[mask])
    rb = rankdata(b[mask])
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return float("nan")
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb))


def auc_score(y_true: Sequence[float], scores: Sequence[float]) -> float:
    """ROC AUC via the Mann-Whitney U statistic (ties handled by average ranks)."""
    y = np.asarray(y_true).astype(float).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    u = float(np.sum(ranks[y == 1])) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def brier_score(y_true: Sequence[float], probs: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean((p[mask] - y[mask]) ** 2))


# ---------------------------------------------------------------------------
# Proportions and correlation tests
# ---------------------------------------------------------------------------


def two_proportion_test(k1: float, n1: float, k2: float, n2: float) -> dict[str, float]:
    """Two-sided test for p2 - p1 with a normal approximation and Wald CI."""
    if n1 <= 0 or n2 <= 0:
        return {"diff": float("nan"), "z": float("nan"), "p_value": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan")}
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2)) if 0 < pooled < 1 else 0.0
    z = (p2 - p1) / se_pooled if se_pooled > 0 else 0.0
    se = math.sqrt(max(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2, 0.0))
    return {
        "diff": p2 - p1,
        "z": z,
        "p_value": min(1.0, 2 * norm_sf(abs(z))),
        "ci_low": (p2 - p1) - 1.96 * se,
        "ci_high": (p2 - p1) + 1.96 * se,
    }


def fisher_z_test(r1: float, n1: float, r2: float, n2: float) -> tuple[float, float]:
    """Test for a difference between two independent correlations (Fisher z)."""
    if not (np.isfinite(r1) and np.isfinite(r2)) or n1 < 4 or n2 < 4:
        return float("nan"), float("nan")
    r1 = max(min(r1, 0.999999), -0.999999)
    r2 = max(min(r2, 0.999999), -0.999999)
    z1 = math.atanh(r1)
    z2 = math.atanh(r2)
    se = math.sqrt(1.0 / (n1 - 3) + 1.0 / (n2 - 3))
    z = (z2 - z1) / se
    return z, min(1.0, 2 * norm_sf(abs(z)))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def finite(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def describe(values: Iterable[float]) -> dict[str, float]:
    """Compact numeric summary used throughout the report."""
    arr = finite(values)
    if arr.size == 0:
        return {k: float("nan") for k in ("n", "mean", "std", "min", "max", "median",
                                          "p10", "p90", "p99", "iqr")}
    q10, q25, q50, q75, q90, q99 = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(q50),
        "p10": float(q10),
        "p90": float(q90),
        "p99": float(q99),
        "iqr": float(q75 - q25),
    }


def clip01(value: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))
