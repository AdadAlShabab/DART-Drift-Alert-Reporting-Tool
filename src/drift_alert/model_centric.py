"""Model-centric drift: predictions, labels and label-free performance estimates.

* Prediction drift compares the live score distribution with the reference one.
* CBPE (confidence-based performance estimation) estimates accuracy/Brier from
  calibrated reference bins under a covariate-shift assumption.
* DLE (direct loss estimation) does the same for regression using a reference
  error model binned by predicted value.
* When (delayed) labels arrive, real metrics replace the estimates.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from drift_alert.config import DriftConfig, Thresholds
from drift_alert.data import Table
from drift_alert.stats import (
    auc_score,
    brier_score,
    clip01,
    cohens_d,
    histogram_counts,
    ks_2samp,
    psi,
    two_proportion_test,
)


# ---------------------------------------------------------------------------
# Labels and metrics
# ---------------------------------------------------------------------------


def extract_target(table: Table, config: DriftConfig) -> np.ndarray:
    """Return the target as float (1 = positive, NaN = missing/unlabeled)."""
    name = config.target.name
    if not name or not table.has(name):
        return np.full(table.n_rows, np.nan)
    kind = table.kinds.get(name, "categorical")
    if config.target.task == "regression":
        return table.numeric(name)

    out = np.full(table.n_rows, np.nan)
    positive = config.target.positive_label
    if kind == "numeric":
        values = table.numeric(name)
        try:
            positive_value = float(positive)
        except (TypeError, ValueError):
            positive_value = 1.0
        finite = np.isfinite(values)
        out[finite] = (values[finite] == positive_value).astype(float)
        return out

    accepted = {str(positive).strip().lower()}
    if str(positive) in ("1", "1.0"):
        accepted |= {"true", "yes", "y", "churn"}
    for i, value in enumerate(table.categorical(name)):
        if value is None:
            continue
        out[i] = 1.0 if str(value).strip().lower() in accepted else 0.0
    return out


def classification_metrics(y: Sequence[float], probs: Sequence[float], threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(probs, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    n = int(y.size)
    if n == 0:
        return {"n": 0}
    pred = (p >= threshold).astype(float)
    tp = float(np.sum((pred == 1) & (y == 1)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    tn = float(np.sum((pred == 0) & (y == 0)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    correct = tp + tn
    ll = float(-np.mean(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1))))
    return {
        "n": n,
        "accuracy": correct / n,
        "n_correct": correct,
        "precision": tp / (tp + fp) if tp + fp > 0 else float("nan"),
        "recall": tp / (tp + fn) if tp + fn > 0 else float("nan"),
        "f1": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan"),
        "auc": auc_score(y, p),
        "brier": brier_score(y, p),
        "logloss": ll,
        "positive_rate": float(np.mean(y)),
        "predicted_positive_rate": float(np.mean(pred)),
    }


def regression_metrics(y: Sequence[float], pred: Sequence[float]) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[mask], pred[mask]
    n = int(y.size)
    if n == 0:
        return {"n": 0}
    residual = pred - y
    denom = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": n,
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": float(1.0 - np.sum(residual**2) / denom) if denom > 0 else float("nan"),
        "mean_residual": float(np.mean(residual)),
        "y_mean": float(np.mean(y)),
    }


def fit_calibration(y: Sequence[float], probs: Sequence[float], n_bins: int = 10) -> dict[str, Any]:
    """Reliability table used by CBPE (reference labels only)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(probs, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if y.size < 50:
        return {}
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        return {}
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, edges.size - 2)
    accuracy, brier = [], []
    for b in range(edges.size - 1):
        mask_b = idx == b
        if mask_b.any():
            yb = y[mask_b]
            accuracy.append(float(np.mean((p[mask_b] >= 0.5) == yb)))
            brier.append(float(np.mean((p[mask_b] - yb) ** 2)))
        else:
            accuracy.append(float("nan"))
            brier.append(float("nan"))
    return {
        "edges": edges.tolist(),
        "accuracy": accuracy,
        "brier": brier,
        "n": int(y.size),
    }


# ---------------------------------------------------------------------------
# Label-free performance estimation
# ---------------------------------------------------------------------------


def _bin_indices(edges: np.ndarray, values: np.ndarray) -> np.ndarray:
    if edges.size < 2:
        return np.zeros(values.size, dtype=int)
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, edges.size - 2)


def estimate_cbpe(
    calibration: dict[str, Any],
    probs: np.ndarray,
    threshold: float = 0.5,
    n_boot: int = 400,
    seed: int = 0,
) -> dict[str, Any]:
    """Estimate accuracy and Brier score without labels (CBPE).

    For each reference reliability bin, take the observed reference accuracy and
    apply it to the live share of that bin. The estimate is valid when the
    relationship between confidence and correctness is stable (covariate shift
    only) -- the report says so explicitly.
    """
    probs = np.asarray(probs, dtype=float)
    probs = probs[np.isfinite(probs)]
    if not calibration or probs.size == 0:
        return {}
    edges = np.asarray(calibration["edges"], dtype=float)
    accuracy = np.asarray(calibration["accuracy"], dtype=float)
    brier = np.asarray(calibration["brier"], dtype=float)
    if edges.size < 2:
        return {}
    idx = _bin_indices(edges, probs)
    est_acc = float(np.nanmean(accuracy[idx]))
    est_brier = float(np.nanmean(brier[idx]))
    rng = np.random.default_rng(seed)
    acc_boot = np.empty(n_boot)
    brier_boot = np.empty(n_boot)
    for i in range(n_boot):
        sample = idx[rng.integers(0, idx.size, idx.size)]
        acc_boot[i] = np.nanmean(accuracy[sample])
        brier_boot[i] = np.nanmean(brier[sample])
    acc_lo, acc_hi = np.quantile(acc_boot, [0.025, 0.975])
    brier_lo, brier_hi = np.quantile(brier_boot, [0.025, 0.975])
    coverage = float(np.mean((probs >= edges[0]) & (probs <= edges[-1])))
    return {
        "method": "CBPE",
        "estimated_accuracy": est_acc,
        "accuracy_ci": [float(acc_lo), float(acc_hi)],
        "estimated_brier": est_brier,
        "brier_ci": [float(brier_lo), float(brier_hi)],
        "coverage": coverage,
        "n": int(probs.size),
        "assumption": "calibration (confidence -> correctness) is stable under covariate shift",
    }


def estimate_dle(
    error_model: dict[str, Any],
    preds: np.ndarray,
    n_boot: int = 400,
    seed: int = 0,
) -> dict[str, Any]:
    """Estimate MAE/RMSE without labels (DLE) by predicted-value bin."""
    preds = np.asarray(preds, dtype=float)
    preds = preds[np.isfinite(preds)]
    if not error_model or preds.size == 0:
        return {}
    edges = np.asarray(error_model["edges"], dtype=float)
    mae = np.asarray(error_model["mae"], dtype=float)
    rmse = np.asarray(error_model["rmse"], dtype=float)
    idx = _bin_indices(edges, preds)
    est_mae = float(np.mean(mae[idx]))
    est_rmse = float(np.sqrt(np.mean(rmse[idx] ** 2)))
    rng = np.random.default_rng(seed)
    mae_boot = np.empty(n_boot)
    rmse_boot = np.empty(n_boot)
    for i in range(n_boot):
        sample = idx[rng.integers(0, idx.size, idx.size)]
        mae_boot[i] = float(np.mean(mae[sample]))
        rmse_boot[i] = float(np.sqrt(np.mean(rmse[sample] ** 2)))
    mae_lo, mae_hi = np.quantile(mae_boot, [0.025, 0.975])
    rmse_lo, rmse_hi = np.quantile(rmse_boot, [0.025, 0.975])
    coverage = float(np.mean((preds >= edges[0]) & (preds <= edges[-1])))
    return {
        "method": "DLE",
        "estimated_mae": est_mae,
        "mae_ci": [float(mae_lo), float(mae_hi)],
        "estimated_rmse": est_rmse,
        "rmse_ci": [float(rmse_lo), float(rmse_hi)],
        "coverage": coverage,
        "n": int(preds.size),
        "assumption": "the reference error model (loss | prediction) is stable",
    }


# ---------------------------------------------------------------------------
# Full model-centric analysis
# ---------------------------------------------------------------------------


def analyse_model(
    config: DriftConfig,
    baseline: Any,
    live: Table,
    live_probs: np.ndarray | None,
    thresholds: Thresholds,
) -> dict[str, Any]:
    """Prediction drift, estimated performance, and real metrics when labels exist."""
    manifest = baseline.manifest
    pred_info = manifest.get("predictions") or {}
    notes: list[str] = []
    if live_probs is None or not pred_info:
        return {
            "available": False,
            "score": 0.0,
            "notes": ["No model/predictions configured; model-centric drift skipped."],
        }

    live_probs = np.asarray(live_probs, dtype=float)
    finite = np.isfinite(live_probs)
    scores = live_probs[finite]
    threshold = float(pred_info.get("threshold", config.model.threshold))
    ref_summary = pred_info.get("summary", {})
    ref_sketch = baseline.arrays.get("pred_sketch")
    n_ref = int(ref_summary.get("n_obs", 0))

    # ---- prediction drift -------------------------------------------
    D = p = float("nan")
    if ref_sketch is not None and scores.size:
        D, p = ks_2samp(scores, ref_sketch, n_b_effective=n_ref)
    ref_edges = np.asarray(pred_info.get("psi", {}).get("edges", [0.0, 1.0]), dtype=float)
    ref_counts = np.asarray(pred_info.get("psi", {}).get("counts", [1.0, 1.0]), dtype=float)
    live_counts = histogram_counts(scores, ref_edges)
    psi_value = psi(ref_counts / ref_counts.sum(), live_counts / live_counts.sum()) if ref_counts.sum() else float("nan")
    mean_shift = float(np.mean(scores) - ref_summary.get("mean", np.nan)) if scores.size else float("nan")
    std_ref = float(ref_summary.get("std", 0.0) or 0.0)
    mean_shift_std = mean_shift / std_ref if std_ref > 0 else float("nan")

    rate_info = None
    if pred_info.get("kind") == "probability":
        ref_rate = float(pred_info.get("rate", float("nan")))
        live_rate = float(np.mean(scores >= threshold)) if scores.size else float("nan")
        rate_info = two_proportion_test(
            ref_rate * n_ref, n_ref, live_rate * scores.size, scores.size
        )
        rate_info.update({"reference": ref_rate, "live": live_rate})

    pred_score = 100.0 * min(
        1.0,
        max(
            clip01(abs(psi_value) / thresholds.psi_major) if np.isfinite(psi_value) else 0.0,
            clip01(abs(D) / 0.30) if np.isfinite(D) else 0.0,
            clip01(abs(rate_info["diff"]) / 0.05) if rate_info and np.isfinite(rate_info["diff"]) else 0.0,
        ),
    )
    hist_edges = np.asarray(pred_info.get("hist", {}).get("edges", ref_edges), dtype=float)
    ref_hist = np.asarray(pred_info.get("hist", {}).get("counts", []), dtype=float)
    live_hist = histogram_counts(scores, hist_edges)

    prediction = {
        "available": True,
        "ks_d": D,
        "p_value": p,
        "psi": psi_value,
        "mean_reference": float(ref_summary.get("mean", np.nan)),
        "mean_live": float(np.mean(scores)) if scores.size else float("nan"),
        "mean_shift": mean_shift,
        "mean_shift_std": mean_shift_std,
        "cohens_d": cohens_d(ref_sketch, scores) if ref_sketch is not None else float("nan"),
        "rate": rate_info,
        "threshold": threshold,
        "score": pred_score,
        "hist": {
            "edges": hist_edges.tolist(),
            "ref_counts": ref_hist.tolist(),
            "live_counts": live_hist.tolist(),
        },
        "n": int(scores.size),
        "reference_n": n_ref,
    }

    # ---- label-free performance -------------------------------------
    estimated: dict[str, Any] = {}
    reference_perf = pred_info.get("performance") or {}
    calibration = pred_info.get("calibration") or {}
    error_model = pred_info.get("error_model") or {}
    if config.target.task == "classification" and calibration:
        estimate = estimate_cbpe(calibration, scores, threshold)
        ref_acc = float(reference_perf.get("accuracy", np.nan))
        if estimate and np.isfinite(ref_acc):
            drop = ref_acc - estimate["estimated_accuracy"]
            drop_ci = [ref_acc - estimate["accuracy_ci"][1], ref_acc - estimate["accuracy_ci"][0]]
            estimate.update(
                {
                    "reference_accuracy": ref_acc,
                    "accuracy_drop": drop,
                    "accuracy_drop_ci": drop_ci,
                    "drop_significant": bool(drop_ci[0] > thresholds.perf_drop_significant),
                    "reference_brier": reference_perf.get("brier"),
                    "accuracy_delta_vs_confidence": None,
                }
            )
            estimate["accuracy_delta_vs_confidence"] = float(
                estimate["estimated_accuracy"] - np.mean(scores)
            )
        estimated = estimate
    elif config.target.task == "regression" and error_model:
        estimate = estimate_dle(error_model, scores)
        ref_mae = float(reference_perf.get("mae", np.nan))
        if estimate and np.isfinite(ref_mae):
            lift = estimate["estimated_mae"] / ref_mae if ref_mae > 0 else float("nan")
            estimate.update(
                {
                    "reference_mae": ref_mae,
                    "mae_ratio": lift,
                    "mae_drop_ci": [
                        ref_mae - estimate["mae_ci"][1],
                        ref_mae - estimate["mae_ci"][0],
                    ],
                    "drop_significant": bool(
                        lift > 1.0 + thresholds.perf_drop_significant
                        and ref_mae - estimate["mae_ci"][1] > 0
                    ),
                }
            )
        estimated = estimate
    else:
        notes.append(
            "No reference calibration/error model available, so performance was not estimated without labels."
        )

    perf_score = 0.0
    if estimated:
        if "accuracy_drop" in estimated and np.isfinite(estimated["accuracy_drop"]):
            perf_score = 100.0 * clip01(estimated["accuracy_drop"] / 0.05)
        elif estimated.get("mae_ratio"):
            perf_score = 100.0 * clip01((estimated["mae_ratio"] - 1.0) / 0.25)

    # ---- real labels (possibly delayed) ------------------------------
    labels = extract_target(live, config) if config.target.name else np.full(live.n_rows, np.nan)
    labeled = np.isfinite(labels)
    label_analysis: dict[str, Any] = {"available": bool(labeled.any())}
    label_score = 0.0
    if labeled.any():
        y = labels[labeled]
        p_labeled = live_probs[labeled]
        coverage = float(labeled.mean())
        if config.target.task == "classification":
            live_perf = classification_metrics(y, p_labeled, threshold)
            ref_acc = reference_perf.get("accuracy")
            ref_correct = reference_perf.get("n_correct")
            ref_n = reference_perf.get("n")
            comparison: dict[str, Any] = {}
            if ref_correct is not None and ref_n:
                test = two_proportion_test(
                    float(ref_correct), float(ref_n), live_perf["n_correct"], float(live_perf["n"])
                )
                comparison = {
                    "accuracy_diff": test["diff"],
                    "p_value": test["p_value"],
                    "ci": [test["ci_low"], test["ci_high"]],
                    "significant_drop": bool(test["ci_high"] < -thresholds.perf_drop_significant),
                }
            ref_rate = float(reference_perf.get("positive_rate", np.nan))
            rate_test = None
            if np.isfinite(ref_rate):
                rate_test = two_proportion_test(
                    ref_rate * ref_n if ref_n else 0.0,
                    float(ref_n or 0),
                    float(np.sum(y == 1)),
                    float(y.size),
                )
                rate_test.update({"reference": ref_rate, "live": float(np.mean(y))})
            label_analysis = {
                "available": True,
                "coverage": coverage,
                "n_labeled": int(y.size),
                "metrics": live_perf,
                "reference_accuracy": ref_acc,
                "comparison": comparison,
                "label_rate": rate_test,
                "delay_days": config.target.delay_days,
                "notes": [],
            }
            if coverage < 0.5:
                label_analysis["notes"].append(
                    f"Only {coverage:.0%} of the batch has labels yet (delay {config.target.delay_days}d); "
                    "metrics describe the older slice only."
                )
            if comparison.get("accuracy_diff") is not None:
                label_score = 100.0 * clip01(
                    max(0.0, -comparison["accuracy_diff"]) / 0.05
                )
        else:
            live_perf = regression_metrics(y, p_labeled)
            ref_mae = float(reference_perf.get("mae", np.nan))
            lift = live_perf["mae"] / ref_mae if np.isfinite(ref_mae) and ref_mae > 0 else float("nan")
            label_analysis = {
                "available": True,
                "coverage": coverage,
                "n_labeled": int(y.size),
                "metrics": live_perf,
                "reference_mae": ref_mae,
                "mae_ratio": lift,
                "delay_days": config.target.delay_days,
            }
            if np.isfinite(lift):
                label_score = 100.0 * clip01((lift - 1.0) / 0.25)
    else:
        notes.append("No labels in the live batch; estimates above are the only performance signal.")

    model_score = max(pred_score, perf_score, label_score)
    if estimated.get("drop_significant") or label_analysis.get("comparison", {}).get("significant_drop"):
        model_score = max(model_score, thresholds.overall_retrain)
        notes.append("Performance degradation is statistically significant.")

    return {
        "available": True,
        "score": float(model_score),
        "prediction_drift": prediction,
        "estimated_performance": estimated,
        "label_analysis": label_analysis,
        "reference_performance": reference_perf,
        "model_version": (manifest.get("model") or {}).get("version"),
        "importances": (manifest.get("model") or {}).get("importances") or {},
        "notes": notes,
        "assumption_note": (
            "Label-free estimates assume the reference calibration/loss model stays valid. "
            "Treat them as directional, not as ground truth."
        ),
    }
