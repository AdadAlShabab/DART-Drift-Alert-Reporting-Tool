"""Multivariate drift: domain classifier, PCA reconstruction error, correlations.

Per-feature tests can all pass while the joint distribution changes (a
dependency flips, or a combination of small shifts moves mass to a new region).
These tests look at the joint structure.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from drift_alert.config import Thresholds
from drift_alert.corrections import benjamini_hochberg
from drift_alert.data import Table
from drift_alert.encoding import FeatureEncoder
from drift_alert.models import fit_logistic, sigmoid
from drift_alert.stats import (
    auc_score,
    clip01,
    fisher_z_test,
    ks_2samp,
    spearman,
)


def _stratified_split(y: np.ndarray, test_fraction: float = 0.4, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for label in (0, 1):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        cut = int(idx.size * (1 - test_fraction))
        train_idx.append(idx[:cut])
        test_idx.append(idx[cut:])
    return np.concatenate(train_idx), np.concatenate(test_idx)


def _auc_ci(y: np.ndarray, scores: np.ndarray, n_boot: int = 300, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = []
    n = y.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        auc = auc_score(y[idx], scores[idx])
        if np.isfinite(auc):
            values.append(auc)
    if not values:
        return float("nan"), float("nan")
    lo, hi = np.quantile(values, [0.025, 0.975])
    return float(lo), float(hi)


def domain_classifier_drift(
    baseline: Any,
    live: Table,
    thresholds: Thresholds,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Train reference-vs-live classifier; AUC > 0.5 means distinguishable."""
    manifest = baseline.manifest
    encoder_spec = manifest.get("encoder")
    ref_matrix = baseline.arrays.get("domain_matrix")
    if not encoder_spec or ref_matrix is None or ref_matrix.size == 0:
        return None
    encoder = FeatureEncoder.from_spec(encoder_spec)
    live_matrix = encoder.transform(live).astype(np.float32)
    if ref_matrix.shape[1] != live_matrix.shape[1]:
        return None
    n = min(ref_matrix.shape[0], live_matrix.shape[0])
    if n < 200:
        return {"available": False, "note": "Not enough rows for a domain classifier."}
    rng = np.random.default_rng(seed)
    ref_idx = rng.choice(ref_matrix.shape[0], size=n, replace=False)
    live_idx = rng.choice(live_matrix.shape[0], size=n, replace=False)
    X = np.vstack([ref_matrix[ref_idx], live_matrix[live_idx]]).astype(float)
    y = np.concatenate([np.zeros(n), np.ones(n)])
    train_idx, test_idx = _stratified_split(y, test_fraction=0.4, seed=seed)
    coef, intercept = fit_logistic(X[train_idx], y[train_idx], l2=1.0, iters=30)
    test_scores = sigmoid(X[test_idx] @ coef + intercept)
    y_test = y[test_idx]
    auc = auc_score(y_test, test_scores)
    lo, hi = _auc_ci(y_test, test_scores, seed=seed + 1)

    # Permutation importance on the held-out set: AUC lost when a column is shuffled.
    base_auc = auc if np.isfinite(auc) else 0.5
    importance_by_column = np.zeros(X.shape[1])
    test_rows = min(test_idx.size, 12000)
    X_test = X[test_idx][:test_rows]
    y_sub = y_test[:test_rows]
    for j in range(X.shape[1]):
        shuffled = X_test[:, j].copy()
        rng.shuffle(shuffled)
        X_perm = X_test.copy()
        X_perm[:, j] = shuffled
        perm_auc = auc_score(y_sub, sigmoid(X_perm @ coef + intercept))
        if np.isfinite(perm_auc):
            importance_by_column[j] = max(0.0, base_auc - perm_auc)
    sizes = encoder.column_sizes()
    feature_importance: dict[str, float] = {}
    offset = 0
    for feature, width in sizes.items():
        feature_importance[feature] = float(np.max(importance_by_column[offset : offset + width])) if width else 0.0
        offset += width
    total = sum(feature_importance.values())
    if total > 0:
        feature_importance = {k: v / total for k, v in feature_importance.items()}
    top = sorted(feature_importance.items(), key=lambda kv: -kv[1])[:8]
    score = 100.0 * clip01((base_auc - 0.5) / (thresholds.domain_auc_strong - 0.5))
    return {
        "available": True,
        "auc": float(base_auc),
        "auc_ci": [lo, hi],
        "n_reference": int(n),
        "n_live": int(live_matrix.shape[0]),
        "notable": bool(base_auc >= thresholds.domain_auc_notable) if np.isfinite(base_auc) else False,
        "strong": bool(base_auc >= thresholds.domain_auc_strong) if np.isfinite(base_auc) else False,
        "top_drivers": [{"feature": f, "importance": w} for f, w in top],
        "score": score,
        "explanation": (
            "A classifier separates reference from live rows. AUC 0.5 means indistinguishable; "
            "the listed features carry the separation."
        ),
    }


def pca_drift(baseline: Any, live: Table) -> dict[str, Any] | None:
    """Reconstruction-error drift using the reference PCA basis."""
    pca = baseline.manifest.get("pca") or {}
    components = baseline.arrays.get("pca_components")
    ref_sketch = baseline.arrays.get("pca_recon_sketch")
    if not pca or components is None or ref_sketch is None:
        return None
    columns = pca["columns"]
    if not all(live.has(c) for c in columns):
        return {"available": False, "note": "Live batch is missing PCA input columns."}
    means = np.asarray(pca["mean"], dtype=float)
    stds = np.asarray(pca["std"], dtype=float)
    raw = np.column_stack([live.numeric(c) for c in columns])
    with np.errstate(invalid="ignore"):
        X = (raw - means) / stds
    X = np.where(np.isfinite(X), X, 0.0)
    X = X - X.mean(axis=0, keepdims=True)
    recon = X - (X @ components.T) @ components
    errors = np.sqrt(np.mean(recon**2, axis=1))
    n_ref = int(pca.get("reference_sample_rows", 0))
    D, p = ks_2samp(errors, ref_sketch, n_b_effective=n_ref)
    ref_mean = float(pca.get("reference_error", {}).get("mean", np.nan))
    live_mean = float(np.mean(errors)) if errors.size else float("nan")
    ratio = live_mean / ref_mean if ref_mean and np.isfinite(ref_mean) and ref_mean > 0 else float("nan")
    score = 100.0 * clip01((ratio - 1.0) / 0.5) if np.isfinite(ratio) else 0.0
    return {
        "available": True,
        "ks_d": D,
        "p_value": p,
        "reference_mean_error": ref_mean,
        "live_mean_error": live_mean,
        "ratio": ratio,
        "n_components": pca.get("n_components"),
        "explained_variance": pca.get("explained_variance"),
        "score": float(score),
        "explanation": (
            "Higher reconstruction error means live rows sit off the reference manifold "
            "(new combinations of otherwise normal values)."
        ),
    }


def correlation_drift(
    baseline: Any,
    live: Table,
    thresholds: Thresholds,
    max_rows: int = 8000,
) -> dict[str, Any] | None:
    """Compare rank-correlation structure; test pairs with Fisher's z."""
    corr = baseline.manifest.get("correlations") or {}
    ref_matrix = baseline.arrays.get("corr_matrix")
    columns = corr.get("columns") or []
    if ref_matrix is None or len(columns) < 2:
        return None
    if not all(live.has(c) for c in columns):
        return {"available": False, "note": "Live batch is missing correlation input columns."}
    subset = live.sample(min(live.n_rows, max_rows), seed=3) if live.n_rows > max_rows else live
    k = len(columns)
    live_matrix = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            rho = spearman(subset.numeric(columns[i]), subset.numeric(columns[j]))
            live_matrix[i, j] = live_matrix[j, i] = rho if np.isfinite(rho) else 0.0
    delta = live_matrix - ref_matrix
    iu = np.triu_indices(k, k=1)
    deltas = delta[iu]
    mean_abs = float(np.mean(np.abs(deltas))) if deltas.size else 0.0
    max_abs = float(np.max(np.abs(deltas))) if deltas.size else 0.0
    frobenius = float(np.sqrt(np.sum(delta**2)))
    n_ref = int(corr.get("n", 0))
    n_live = int(subset.n_rows)

    pairs = []
    p_values = []
    for idx, (i, j) in enumerate(zip(iu[0], iu[1])):
        z_stat, p_val = fisher_z_test(ref_matrix[i, j], n_ref, live_matrix[i, j], n_live)
        pairs.append(
            {
                "pair": [columns[i], columns[j]],
                "reference": float(ref_matrix[i, j]),
                "live": float(live_matrix[i, j]),
                "delta": float(deltas[idx]),
                "p_value": p_val,
            }
        )
        p_values.append(p_val)
    rejection = benjamini_hochberg(p_values, thresholds.fdr)["rejected"]
    for pair, rejected in zip(pairs, rejection):
        pair["significant"] = bool(rejected)
    pairs.sort(key=lambda item: -abs(item["delta"]))
    significant_pairs = [p for p in pairs if p["significant"]]
    top = pairs[:6]
    score = 100.0 * max(clip01(max_abs / 0.40), clip01(mean_abs / 0.15))
    return {
        "available": True,
        "mean_abs_delta": mean_abs,
        "max_abs_delta": max_abs,
        "frobenius": frobenius,
        "n_pairs_tested": len(pairs),
        "n_pairs_significant": len(significant_pairs),
        "top_pairs": top,
        "significant_pairs": significant_pairs[:6],
        "n": n_live,
        "score": float(score),
        "explanation": (
            "Rank-correlation changes show the relationship between features moving, which "
            "univariate tests cannot see."
        ),
    }


def analyse_multivariate(
    baseline: Any,
    live: Table,
    thresholds: Thresholds,
    seed: int = 0,
) -> dict[str, Any]:
    domain = domain_classifier_drift(baseline, live, thresholds, seed=seed)
    pca = pca_drift(baseline, live)
    correlation = correlation_drift(baseline, live, thresholds)
    scores = [
        part.get("score", 0.0)
        for part in (domain, pca, correlation)
        if part and part.get("available", True)
    ]
    score = max(scores) if scores else 0.0
    notes = []
    if domain and domain.get("available") and domain.get("notable"):
        notes.append(
            f"Domain classifier AUC {domain['auc']:.2f} - the joint distribution is distinguishable."
        )
    if correlation and correlation.get("n_pairs_significant"):
        notes.append(
            f"{correlation['n_pairs_significant']} feature pair(s) changed correlation after FDR control."
        )
    return {
        "domain": domain,
        "pca": pca,
        "correlation": correlation,
        "score": float(score),
        "notes": notes,
    }
