"""Composite scoring and the retrain / investigate / ignore recommendation.

The rules are deliberately explicit and conservative:

1. Blocking data-quality failures -> *investigate* (drift stats are not
   trustworthy until the pipeline is fixed).
2. Significant performance degradation, or drift in several of the model's most
   important features together with prediction drift -> *retrain*.
3. A high composite score -> *retrain*.
4. Moderate effects, a notable domain-classifier AUC or quality warnings ->
   *investigate*.
5. Otherwise -> *ignore* (the report still lists statistically significant but
   immaterial changes).
"""

from __future__ import annotations

from typing import Any

from drift_alert.config import DriftConfig, Thresholds
from drift_alert.formatting import fmt_num, fmt_p, fmt_pct

def _dimension_weights(has_model: bool, has_multivariate: bool) -> dict[str, float]:
    weights = {"univariate": 0.40, "model": 0.30 if has_model else 0.0, "multivariate": 0.20 if has_multivariate else 0.0, "quality": 0.10}
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def build_verdict(
    config: DriftConfig,
    univariate: dict[str, Any],
    multivariate: dict[str, Any],
    model: dict[str, Any],
    quality: dict[str, Any],
    thresholds: Thresholds,
) -> dict[str, Any]:
    features = univariate.get("features", [])
    has_model = bool(model.get("available"))
    has_multivariate = bool(multivariate.get("domain") or multivariate.get("pca") or multivariate.get("correlation"))
    weights = _dimension_weights(has_model, has_multivariate)

    dimensions = {
        "univariate": float(univariate.get("weighted_score", 0.0)),
        "multivariate": float(multivariate.get("score", 0.0)),
        "model": float(model.get("score", 0.0)),
        "quality": float(quality.get("score", 0.0)),
    }
    overall = sum(dimensions[k] * weights[k] for k in weights)

    significant_material = [f for f in features if f["significant"] and f["material"]]
    important = sorted(
        [f for f in features if (f.get("importance") or 0) > 0],
        key=lambda f: -(f.get("importance") or 0),
    )
    max_importance = important[0]["importance"] if important else 0.0
    important_drifted = [
        f for f in significant_material
        if (f.get("importance") or 0) >= 0.5 * max_importance and f["score"] >= 45
    ]
    blocking = quality.get("blocking") or []
    estimated = model.get("estimated_performance") or {}
    label_analysis = model.get("label_analysis") or {}
    comparison = label_analysis.get("comparison") or {}
    prediction = model.get("prediction_drift") or {}
    domain = multivariate.get("domain") or {}
    domain_auc = domain.get("auc")
    perf_drop = estimated.get("accuracy_drop")
    perf_drop_significant = bool(estimated.get("drop_significant")) or bool(comparison.get("significant_drop"))
    prediction_drifted = float(prediction.get("score", 0.0)) >= 45
    warnings = [c for c in quality.get("checks", []) if c["status"] in ("warn", "critical")]
    high_warnings = [c for c in warnings if c["status"] == "critical"]

    reasons: list[str] = []
    actions: list[str] = []

    if blocking:
        decision = "investigate"
        severity = "high"
        reasons.append(
            "Blocking data-quality failure: " + blocking[0]["detail"]
        )
        for item in blocking[:4]:
            actions.append(f"Fix data pipeline ({item['title']}): {item['detail']}")
    elif perf_drop_significant or (len(important_drifted) >= 2 and prediction_drifted):
        decision = "retrain"
        severity = "high"
        if perf_drop_significant:
            if perf_drop is not None:
                reasons.append(
                    f"Estimated accuracy dropped {fmt_num(perf_drop * 100, 1)} pts "
                    f"(95% CI {fmt_num((estimated.get('accuracy_drop_ci') or [0, 0])[0] * 100, 1)} to "
                    f"{fmt_num((estimated.get('accuracy_drop_ci') or [0, 0])[1] * 100, 1)}) - "
                    "the model no longer fits the live population."
                )
            else:
                reasons.append("Delayed labels confirm a statistically significant performance drop.")
        else:
            names = ", ".join(f["feature"] for f in important_drifted[:3])
            reasons.append(
                f"Drift hit {len(important_drifted)} of the model's top features ({names}) and the "
                f"prediction distribution moved (PSI {fmt_num(prediction.get('psi'), 2)})."
            )
    elif overall >= thresholds.overall_retrain:
        decision = "retrain"
        severity = "high"
        reasons.append(
            f"Composite drift score {overall:.0f}/100 is above the retrain threshold "
            f"({thresholds.overall_retrain:.0f})."
        )
    elif (
        overall >= thresholds.overall_investigate
        or any(f["status"] in ("major", "moderate") for f in features)
        or (domain_auc is not None and domain_auc >= thresholds.domain_auc_notable)
        or high_warnings
    ):
        decision = "investigate"
        severity = "medium"
        if domain_auc is not None and domain_auc >= thresholds.domain_auc_notable:
            reasons.append(
                f"Joint distribution changed (domain-classifier AUC {domain_auc:.2f}) but no "
                "significant performance loss was measured."
            )
        elif significant_material:
            reasons.append(
                f"{len(significant_material)} feature(s) drift materially, but the effect on the "
                "model is not yet large enough to justify retraining."
            )
        else:
            reasons.append(
                f"Composite drift score {overall:.0f}/100 is in the investigate band "
                f"({thresholds.overall_investigate:.0f}-{thresholds.overall_retrain:.0f})."
            )
        if high_warnings:
            reasons.append(high_warnings[0]["detail"])
    else:
        decision = "ignore"
        severity = "low"
        if univariate.get("n_significant"):
            reasons.append(
                f"{univariate['n_significant']} feature(s) are statistically significant after FDR "
                "control, but every effect size is below the materiality threshold - a large sample "
                "makes tiny differences detectable. No action needed."
            )
        else:
            reasons.append(
                f"No material drift: composite score {overall:.0f}/100, "
                f"domain AUC {fmt_num(domain_auc, 2) if domain_auc is not None else 'n/a'}."
            )

    # Actions ----------------------------------------------------------
    if any(c["id"] == "quality.scale_change" for c in warnings):
        scale = next(c for c in warnings if c["id"] == "quality.scale_change")
        actions.append(f"Fix the '{scale['column']}' unit/conversion in the upstream pipeline before retraining.")
    if any(c["id"] == "quality.stale_feed" for c in warnings):
        actions.append("Check the ingestion job: the newest event is older than the freshness budget.")
    null_spikes = [c for c in warnings if c["id"] == "quality.null_rate_spike"]
    if null_spikes:
        actions.append(
            "Review missing-value handling for " + ", ".join(c["column"] for c in null_spikes[:3]) + "."
        )
    duplicates = next((c for c in warnings if c["id"] == "quality.duplicates"), None)
    if duplicates and duplicates["status"] != "pass":
        actions.append(
            f"De-duplicate the batch before scoring ({fmt_pct(duplicates.get('value'))} repeated rows)."
        )
    if decision == "retrain":
        actions.append(
            f"Retrain {config.target.task or 'the model'} on a window that covers the new regime, "
            "then run `drift baseline create` to version the new fingerprint."
        )
    if decision == "investigate":
        actions.append(
            "Confirm whether the changes are expected (pricing, campaign, seasonality, new plan) "
            "before retraining; no action if the shift is intentional and performance holds."
        )
    if decision == "ignore":
        actions.append("No action. Keep monitoring on the current cadence.")

    # Narrative --------------------------------------------------------
    narrative: list[str] = []
    for feature in sorted(significant_material, key=lambda f: -(f.get("contribution") or 0))[:4]:
        importance = feature.get("importance")
        suffix = f" ({fmt_pct(importance)} of model importance)" if importance else ""
        narrative.append(f"`{feature['feature']}`: {feature['interpretation']}{suffix}")
    if prediction.get("available"):
        rate = prediction.get("rate")
        rate_text = (
            f"; predicted positive rate {fmt_pct(rate['reference'])} -> {fmt_pct(rate['live'])}"
            if rate
            else ""
        )
        narrative.append(
            f"Model output: PSI {fmt_num(prediction.get('psi'), 2)} "
            f"(KS p = {fmt_p(prediction.get('p_value'))}){rate_text}."
        )
    if estimated.get("estimated_accuracy") is not None:
        narrative.append(
            f"Label-free estimate: accuracy {fmt_pct(estimated['estimated_accuracy'])} "
            f"(95% CI {fmt_pct(estimated['accuracy_ci'][0])} - {fmt_pct(estimated['accuracy_ci'][1])}) "
            f"vs {fmt_pct(estimated.get('reference_accuracy'))} at training time."
        )
    if label_analysis.get("available"):
        metrics = label_analysis.get("metrics", {})
        narrative.append(
            f"Delayed labels: {label_analysis['n_labeled']:,} rows ({fmt_pct(label_analysis['coverage'])}). "
            f"Live accuracy {fmt_pct(metrics.get('accuracy'))}, AUC {fmt_num(metrics.get('auc'), 2)}."
        )
    if domain.get("available"):
        drivers = ", ".join(d["feature"] for d in domain.get("top_drivers", [])[:3])
        narrative.append(
            f"Domain classifier AUC {domain['auc']:.2f} (95% CI {domain['auc_ci'][0]:.2f}-{domain['auc_ci'][1]:.2f}); "
            f"top drivers: {drivers}."
        )
    for check in high_warnings[:2]:
        if check["id"] != "quality.scale_change":
            narrative.append(f"Data quality: {check['detail']}")
    narrative.extend(model.get("notes", [])[:2])

    return {
        "decision": decision,
        "severity": severity,
        "headline": {
            "retrain": "Retrain recommended",
            "investigate": "Investigate before acting",
            "ignore": "No material drift",
        }[decision],
        "overall_score": round(float(overall), 1),
        "dimension_scores": {k: round(v, 1) for k, v in dimensions.items() if k != "model" or has_model},
        "weights": weights,
        "reasons": reasons,
        "actions": actions,
        "narrative": narrative,
        "n_features_tested": univariate.get("n_tested", 0),
        "n_features_significant": univariate.get("n_significant", 0),
        "n_features_material": univariate.get("n_material", 0),
        "important_drifted": [f["feature"] for f in important_drifted],
        "quality_blocking": [b["id"] for b in blocking],
        "perf_drop_significant": perf_drop_significant,
        "prediction_drifted": prediction_drifted,
        "domain_auc": domain_auc,
    }
