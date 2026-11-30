"""Multiple-testing control and resampling utilities."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> dict[str, np.ndarray]:
    """Benjamini-Hochberg step-up FDR control.

    Returns ``q_values`` (monotone adjusted p-values) and the rejection mask at
    the requested FDR. NaNs are preserved and never rejected.
    """
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    rejected = np.zeros(p.shape, dtype=bool)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return {"q_values": q, "rejected": rejected}
    idx = np.flatnonzero(valid)
    order = idx[np.argsort(p[idx])]
    ranked = p[order]
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    q[order] = adjusted
    rejected[order] = adjusted < alpha
    return {"q_values": q, "rejected": rejected}


def monte_carlo_chi2_pvalue(
    ref_counts: np.ndarray, live_n: int, chi2_observed: float, n_sim: int = 1000, seed: int = 0
) -> float:
    """Monte-Carlo p-value for a chi-square statistic whose expected counts are small.

    Draws live category counts from the reference multinomial and recomputes the
    statistic, which is valid when the asymptotic chi-square approximation is not.
    """
    ref = np.asarray(ref_counts, dtype=float)
    if ref.sum() <= 0 or live_n <= 0:
        return float("nan")
    probs = ref / ref.sum()
    rng = np.random.default_rng(seed)
    simulated = rng.multinomial(live_n, probs, size=n_sim)
    expected = probs * live_n
    expected = np.where(expected <= 0, np.nan, expected)
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = np.nansum((simulated - expected) ** 2 / expected, axis=1)
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return float("nan")
    return float((1 + np.sum(stats >= chi2_observed)) / (1 + stats.size))
