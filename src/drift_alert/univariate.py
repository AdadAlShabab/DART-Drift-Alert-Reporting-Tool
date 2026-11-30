"""Univariate drift detection with automatic test selection and FDR control.

Test choice per type:

* numeric      -- two-sample KS (p-value) + Wasserstein (effect) + PSI (magnitude)
* categorical  -- chi-square (or Monte Carlo when expected counts are small)
                  + Jensen-Shannon + PSI + unseen-category rate
* text         -- vocabulary chi-square + token JS + length KS/PSI
                  + hashed-embedding centroid distance

Every feature gets one *primary* p-value. Benjamini-Hochberg is applied across
those primary p-values only, so the FDR statement is honest. Supporting tests
are reported with raw p-values and labelled as such.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from drift_alert.config import DriftConfig, FeatureSpec, Thresholds
from drift_alert.corrections import benjamini_hochberg, monte_carlo_chi2_pvalue
from drift_alert.data import Table
from drift_alert.formatting import fmt_num, fmt_p, fmt_pct, fmt_signed_pct
from drift_alert.stats import (
    chi2_sf,
    cohens_d,
    cramers_v,
    histogram_counts,
    js_distance,
    ks_2samp,
    norm_sf,
    psi,
    wasserstein_1d,
)
from drift_alert.text import cosine_distance, embed_texts, tokenize


def _score_from(components: dict[str, tuple[float, float]]) -> float:
    best = 0.0
    for value, threshold in components.values():
        if value is None or not np.isfinite(value) or threshold <= 0:
            continue
        best = max(best, abs(float(value)) / threshold)
    return round(100.0 * min(1.0, best), 1)


def _status(score: float, significant: bool, thresholds: Thresholds) -> str:
    if significant and score >= 70:
        return "major"
    if significant and score >= 45:
        return "moderate"
    if significant and score >= thresholds.material_score:
        return "minor"
    if significant:
        return "statistical_only"
    if score >= 45:
        return "watch"
    return "none"


def _psi_label(value: float, thresholds: Thresholds) -> str:
    if not np.isfinite(value):
        return "n/a"
    if value < thresholds.psi_moderate:
        return "stable"
    if value < thresholds.psi_major:
        return "moderate"
    return "major"


def _base_result(feature: FeatureSpec, kind: str, n_ref: int, n_live: int, missing: float) -> dict[str, Any]:
    return {
        "feature": feature.name,
        "kind": kind,
        "unit": feature.unit,
        "description": feature.description,
        "n_ref": int(n_ref),
        "n_live": int(n_live),
        "missing_rate_live": float(missing),
        "tests": [],
        "primary_test": None,
        "test_choice": "",
        "primary_p": float("nan"),
        "q_value": float("nan"),
        "significant": False,
        "effects": {},
        "score": 0.0,
        "status": "none",
        "material": False,
        "importance": None,
        "importance_weight": 0.0,
        "contribution": 0.0,
        "hist": None,
        "changes": [],
        "notes": [],
        "interpretation": "",
    }


def analyse_features(
    config: DriftConfig,
    baseline: Any,
    live: Table,
    thresholds: Thresholds,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for feature in config.features:
        info = baseline.feature(feature.name)
        if not info:
            continue
        kind = info.get("kind")
        if kind in ("id", "datetime"):
            continue
        if not live.has(feature.name):
            continue
        try:
            if kind == "numeric":
                result = _numeric_result(feature, info, baseline, live, thresholds)
            elif kind == "categorical":
                result = _categorical_result(feature, info, live, thresholds)
            elif kind == "text":
                result = _text_result(feature, info, baseline, live, thresholds)
            else:
                continue
        except Exception as exc:  # keep the report alive if one column is malformed
            result = _base_result(
                feature,
                str(kind),
                int((info.get("summary") or {}).get("n_obs", 0)),
                live.n_rows,
                float(np.mean(live.missing_mask(feature.name))),
            )
            result["notes"].append(f"Analysis failed for this column: {exc}")
            result["interpretation"] = "Could not analyse this column."
        results.append(result)

    # ---- multiple testing correction over primary p-values -----------
    p_values = [r["primary_p"] if np.isfinite(r["primary_p"]) else np.nan for r in results]
    bh = benjamini_hochberg(p_values, thresholds.fdr)
    for result, q_value, rejected in zip(results, bh["q_values"], bh["rejected"]):
        result["q_value"] = float(q_value) if np.isfinite(q_value) else float("nan")
        result["significant"] = bool(rejected)
        result["material"] = result["score"] >= thresholds.material_score
        result["status"] = _status(result["score"], result["significant"], thresholds)

    # ---- importance weighting ---------------------------------------
    importances = (baseline.manifest.get("model") or {}).get("importances") or {}
    tested = {r["feature"] for r in results}
    usable = {name: float(weight) for name, weight in importances.items() if name in tested}
    if usable and sum(usable.values()) > 0:
        total = sum(usable.values())
        for result in results:
            weight = usable.get(result["feature"], 0.0)
            result["importance"] = weight / total
            result["importance_weight"] = weight / total
        weighted = sum(r["score"] * (r["importance"] or 0.0) for r in results)
        weighted_score = weighted / 1.0  # importances sum to 1 across model features
        contributions = [
            (r["feature"], r["score"] * (r["importance"] or 0.0), r["score"], r["importance"] or 0.0)
            for r in results
            if (r["importance"] or 0.0) > 0
        ]
    else:
        for result in results:
            result["importance"] = None
            result["importance_weight"] = 1.0 / max(len(results), 1)
        weighted_score = float(np.mean([r["score"] for r in results])) if results else 0.0
        contributions = [(r["feature"], r["score"] / max(len(results), 1), r["score"], 0.0) for r in results]

    total_contribution = sum(c[1] for c in contributions) or 1.0
    for result in results:
        contribution = next((c[1] for c in contributions if c[0] == result["feature"]), 0.0)
        result["contribution"] = round(100.0 * contribution / total_contribution, 1)
        if not result["interpretation"]:
            result["interpretation"] = "No material change detected."

    top_drivers = [
        {"feature": name, "score": score, "importance": imp, "share": round(100.0 * value / total_contribution, 1)}
        for name, value, score, imp in sorted(contributions, key=lambda c: -c[1])[:8]
        if value > 0
    ]

    n_significant = sum(1 for r in results if r["significant"])
    n_material = sum(1 for r in results if r["material"])
    drifted = [r["feature"] for r in results if r["status"] in ("minor", "moderate", "major")]
    notes = []
    if results and n_significant == 0 and any(np.isfinite(r["primary_p"]) for r in results):
        notes.append(
            f"No feature passed Benjamini-Hochberg FDR {thresholds.fdr} "
            f"({len(results)} features tested)."
        )
    return {
        "features": results,
        "weighted_score": round(float(weighted_score), 1),
        "n_tested": len(results),
        "n_significant": n_significant,
        "n_material": n_material,
        "drifted_features": drifted,
        "top_drivers": top_drivers,
        "notes": notes,
        "used_importance_weighting": bool(usable),
    }


# ---------------------------------------------------------------------------
# Numeric
# ---------------------------------------------------------------------------


def _numeric_result(
    feature: FeatureSpec,
    info: dict[str, Any],
    baseline: Any,
    live: Table,
    thresholds: Thresholds,
) -> dict[str, Any]:
    values = live.numeric(feature.name)
    finite = values[np.isfinite(values)]
    summary = info["summary"]
    n_ref = int(summary.get("n_obs", 0))
    result = _base_result(
        feature, "numeric", n_ref, int(finite.size), float(np.mean(~np.isfinite(values)))
    )
    result["hist"] = {
        "kind": "numeric",
        "edges": info["hist"]["edges"],
        "ref_counts": info["hist"]["counts"],
        "live_counts": histogram_counts(finite, np.asarray(info["hist"]["edges"], dtype=float)).tolist(),
    }
    if finite.size == 0:
        result["notes"].append("No non-null values in the live batch.")
        result["interpretation"] = "Column is empty in the live batch."
        return result

    ref_sketch = baseline.sketch(feature.name)
    effects = result["effects"]
    effects["missing_rate_ref"] = summary.get("missing_rate")
    effects["median_ref"] = summary.get("median")
    effects["median_live"] = float(np.median(finite))
    ref_median = summary.get("median")
    if ref_median not in (None, 0) and np.isfinite(ref_median):
        effects["median_shift_pct"] = float(effects["median_live"] / ref_median - 1.0)
    p90_ref = summary.get("p90")
    p90_live = float(np.quantile(finite, 0.90))
    effects["p90_ref"] = p90_ref
    effects["p90_live"] = p90_live
    if p90_ref not in (None, 0) and np.isfinite(p90_ref):
        effects["p90_shift_pct"] = float(p90_live / p90_ref - 1.0)

    if ref_sketch is not None and finite.size >= 2:
        d_stat, p_value = ks_2samp(finite, ref_sketch, n_b_effective=n_ref)
        effects["ks_d"] = d_stat
        result["primary_p"] = p_value
        result["primary_test"] = "ks_2samp"
        result["tests"].append(
            {
                "name": "ks_2samp",
                "statistic": d_stat,
                "p_value": p_value,
                "note": "Two-sample KS; p-value uses the reference sample size (sketch CDF).",
            }
        )
        w1 = wasserstein_1d(finite, ref_sketch)
        std_ref = float(summary.get("std") or 0.0)
        effects["wasserstein"] = w1
        effects["wasserstein_std"] = w1 / std_ref if std_ref > 0 else float("nan")
        effects["cohens_d"] = cohens_d(ref_sketch, finite)

    psi_edges = np.asarray(info["psi"]["edges"], dtype=float)
    ref_counts = np.asarray(info["psi"]["counts"], dtype=float)
    if ref_counts.sum() > 0:
        live_counts = histogram_counts(finite, psi_edges)
        psi_value = psi(ref_counts / ref_counts.sum(), live_counts / live_counts.sum())
        effects["psi"] = psi_value

    ref_min, ref_max = summary.get("min"), summary.get("max")
    if ref_min is not None and ref_max is not None:
        outside = float(np.mean((finite < ref_min) | (finite > ref_max)))
        effects["share_outside_training_range"] = outside

    if finite.size < thresholds.min_n:
        result["primary_p"] = float("nan")
        result["notes"].append(
            f"Only {finite.size} live values (minimum {thresholds.min_n}); reporting effect sizes without a p-value."
        )
        result["test_choice"] = (
            f"numeric; {finite.size:,} live values is below the {thresholds.min_n}-value minimum "
            "-> effect sizes only (PSI, Wasserstein), no p-value."
        )
    else:
        result["test_choice"] = (
            f"numeric; n_ref={n_ref:,} and n_live={finite.size:,} >= {thresholds.min_n} "
            "-> two-sample KS for the p-value, Wasserstein + PSI for magnitude."
        )

    result["score"] = _score_from(
        {
            "psi": (effects.get("psi", float("nan")), thresholds.psi_major),
            "wasserstein_std": (effects.get("wasserstein_std", float("nan")), 0.50),
            "ks": (effects.get("ks_d", float("nan")), 0.30),
            "mean_shift": (effects.get("cohens_d", float("nan")), 0.50),
        }
    )

    unit = f" {feature.unit}" if feature.unit else ""
    parts = []
    if "median_shift_pct" in effects:
        parts.append(
            f"median {fmt_num(ref_median)}{unit} -> {fmt_num(effects['median_live'])}{unit} "
            f"({fmt_signed_pct(effects['median_shift_pct'])})"
        )
    if np.isfinite(effects.get("psi", float("nan"))):
        parts.append(f"PSI {effects['psi']:.2f} ({_psi_label(effects['psi'], thresholds)})")
    if effects.get("share_outside_training_range", 0) > 0:
        parts.append(
            f"{fmt_pct(effects['share_outside_training_range'])} of live values outside the training range"
        )
    if np.isfinite(effects.get("wasserstein_std", float("nan"))):
        parts.append(f"W1 {fmt_num(effects.get('wasserstein'))} ({effects['wasserstein_std']:.2f} pooled SD)")
    if np.isfinite(result["primary_p"]) and result["primary_p"] < thresholds.fdr:
        parts.append(f"KS p = {fmt_p(result['primary_p'])}")
    result["interpretation"] = "; ".join(parts) + "." if parts else "No material change detected."
    return result


# ---------------------------------------------------------------------------
# Categorical
# ---------------------------------------------------------------------------


def _categorical_result(
    feature: FeatureSpec,
    info: dict[str, Any],
    live: Table,
    thresholds: Thresholds,
) -> dict[str, Any]:
    raw = live.categorical(feature.name)
    live_values = [str(v) for v in raw if v is not None]
    n_ref = int(info.get("n_obs", 0))
    result = _base_result(
        feature, "categorical", n_ref, len(live_values), float(np.mean([v is None for v in raw]))
    )
    if not live_values:
        result["notes"].append("No non-null values in the live batch.")
        result["interpretation"] = "Column is empty in the live batch."
        return result

    categories = info.get("categories", [])
    levels = [c["value"] for c in categories if c["value"] != "__other__"]
    ref_counts = np.array([c["count"] for c in categories if c["value"] != "__other__"], dtype=float)
    ref_other = n_ref - ref_counts.sum()
    counts = Counter(live_values)
    n_live = len(live_values)
    live_counts = np.array([counts.get(level, 0) for level in levels], dtype=float)
    live_other = n_live - live_counts.sum()

    ref_vec = np.append(ref_counts, max(0.0, ref_other))
    live_vec = np.append(live_counts, max(0.0, live_other))
    expected = ref_vec / max(ref_vec.sum(), 1) * n_live
    valid = expected > 0
    chi2 = float(np.sum((live_vec[valid] - expected[valid]) ** 2 / expected[valid]))
    df = max(1, int(valid.sum()) - 1)
    if expected[valid].min() >= 5 and df >= 1:
        p_value = chi2_sf(chi2, df)
        method = "asymptotic"
    else:
        p_value = monte_carlo_chi2_pvalue(ref_vec, n_live, chi2, n_sim=1000, seed=0)
        method = "monte-carlo (small expected counts)"

    min_expected = float(expected[valid].min()) if valid.any() else 0.0
    result["primary_p"] = p_value
    result["primary_test"] = "chi2"
    result["test_choice"] = (
        f"categorical; {int(valid.sum())} buckets, smallest expected count {min_expected:.1f} "
        f"-> {method} chi-square; Jensen-Shannon + PSI for magnitude."
    )
    result["tests"].append(
        {
            "name": "chi2",
            "statistic": chi2,
            "p_value": p_value,
            "note": f"Chi-square homogeneity over {valid.sum()} categories ({method}).",
        }
    )
    ref_rates = ref_vec / max(ref_vec.sum(), 1)
    live_rates = live_vec / max(n_live, 1)
    js = js_distance(ref_rates, live_rates)
    psi_value = psi(ref_rates, live_rates)
    cramers = cramers_v(chi2, float(n_live), 2, int(valid.sum()))
    known = set(levels)
    unseen = [v for v in live_values if v not in known]
    unseen_rate = len(unseen) / n_live
    unseen_counter = Counter(unseen)

    effects = result["effects"]
    effects.update(
        {
            "chi2": chi2,
            "df": df,
            "js_distance": js,
            "psi": psi_value,
            "cramers_v": cramers,
            "unseen_rate": unseen_rate,
            "n_unique_ref": info.get("n_unique"),
            "n_unique_live": len(counts),
            "entropy_ref": info.get("entropy"),
        }
    )

    changes = []
    for level, ref_count, live_count in zip(levels, ref_counts, live_counts):
        ref_rate = ref_count / max(ref_vec.sum(), 1)
        live_rate = live_count / n_live
        changes.append(
            {
                "value": level,
                "reference": float(ref_rate),
                "live": float(live_rate),
                "delta": float(live_rate - ref_rate),
                "unseen": False,
            }
        )
    for value, count in unseen_counter.most_common(5):
        changes.append(
            {
                "value": value,
                "reference": 0.0,
                "live": count / n_live,
                "delta": count / n_live,
                "unseen": True,
            }
        )
    changes.sort(key=lambda item: -abs(item["delta"]))
    result["changes"] = changes[:6]

    result["score"] = _score_from(
        {
            "psi": (psi_value, thresholds.psi_major),
            "js": (js, 0.20),
            "unseen": (unseen_rate, 0.05),
            "cramers_v": (effects["cramers_v"], 0.20),
        }
    )

    parts = []
    if result["changes"]:
        top = result["changes"][0]
        label = "new category " if top["unseen"] else ""
        parts.append(
            f"{label}'{top['value']}' {fmt_pct(top['reference'])} -> {fmt_pct(top['live'])} "
            f"({fmt_signed_pct(top['delta'])})"
        )
    if unseen_rate > 0:
        parts.append(f"{fmt_pct(unseen_rate)} of live values are categories unseen at training time")
    if np.isfinite(psi_value):
        parts.append(f"PSI {psi_value:.2f} ({_psi_label(psi_value, thresholds)})")
    if info.get("truncated"):
        result["notes"].append(
            "Reference categories were truncated to the 300 most frequent; rare categories are folded into '__other__'."
        )
    result["interpretation"] = "; ".join(parts) + "." if parts else "No material change detected."
    return result


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------


def _text_result(
    feature: FeatureSpec,
    info: dict[str, Any],
    baseline: Any,
    live: Table,
    thresholds: Thresholds,
) -> dict[str, Any]:
    texts = live.text(feature.name)
    length_info = info["length"]
    lengths = np.array([len(t.split()) for t in texts], dtype=float)
    n_ref = int(length_info["summary"].get("n_obs", 0))
    result = _base_result(feature, "text", n_ref, len(texts), float(np.mean([t == "" for t in texts])))
    result["hist"] = {
        "kind": "length",
        "edges": length_info["hist"]["edges"],
        "ref_counts": length_info["hist"]["counts"],
        "live_counts": histogram_counts(lengths, np.asarray(length_info["hist"]["edges"], dtype=float)).tolist(),
    }

    ref_length_sketch = baseline.sketch(feature.name)
    effects = result["effects"]
    effects["mean_length_ref"] = length_info["summary"].get("mean")
    effects["mean_length_live"] = float(np.mean(lengths)) if lengths.size else float("nan")

    if ref_length_sketch is not None and lengths.size >= 2:
        d_stat, p_len = ks_2samp(lengths, ref_length_sketch, n_b_effective=n_ref)
        effects["length_ks_d"] = d_stat
        result["tests"].append(
            {"name": "length_ks", "statistic": d_stat, "p_value": p_len,
             "note": "KS on document length (words)."}
        )
        length_edges = np.asarray(length_info["psi"]["edges"], dtype=float)
        ref_counts = np.asarray(length_info["psi"]["counts"], dtype=float)
        if ref_counts.sum() > 0:
            live_counts = histogram_counts(lengths, length_edges)
            effects["length_psi"] = psi(ref_counts / ref_counts.sum(), live_counts / live_counts.sum())

    tokens: Counter[str] = Counter()
    total_tokens = 0
    for text in texts[:20_000]:
        doc_tokens = tokenize(text)
        tokens.update(doc_tokens)
        total_tokens += len(doc_tokens)

    vocab = info.get("vocabulary", {})
    ref_top = vocab.get("top", [])
    ref_total = int(vocab.get("total_tokens", 0))
    ref_tail_rate = float(vocab.get("tail_rate", 0.0))
    effects["tail_rate_ref"] = ref_tail_rate
    if total_tokens > 0 and ref_total > 0:
        focus = [entry["value"] for entry in ref_top[:200]]
        focus += [token for token, _ in tokens.most_common(50) if token not in focus][:50]
        ref_lookup = {entry["value"]: entry["count"] for entry in ref_top}
        ref_vec = np.array([ref_lookup.get(token, 0) for token in focus] + [max(0, ref_total - sum(ref_lookup.get(t, 0) for t in focus))], dtype=float)
        live_vec = np.array([tokens.get(token, 0) for token in focus] + [max(0, total_tokens - sum(tokens.get(t, 0) for t in focus))], dtype=float)
        expected = ref_vec / ref_vec.sum() * total_tokens
        valid = expected > 0
        chi2 = float(np.sum((live_vec[valid] - expected[valid]) ** 2 / expected[valid]))
        df = max(1, int(valid.sum()) - 1)
        if expected[valid].min() >= 5:
            p_vocab = chi2_sf(chi2, df)
            method = "asymptotic"
        else:
            p_vocab = monte_carlo_chi2_pvalue(ref_vec, total_tokens, chi2, n_sim=800, seed=0)
            method = "monte-carlo"
        result["primary_p"] = p_vocab
        result["primary_test"] = "vocabulary_chi2"
        result["test_choice"] = (
            f"text; {total_tokens:,} live tokens over {int(valid.sum())} vocabulary buckets "
            f"-> {method} token chi-square; length KS + centroid distance are supporting tests."
        )
        result["tests"].append(
            {
                "name": "vocabulary_chi2",
                "statistic": chi2,
                "p_value": p_vocab,
                "note": f"Token-frequency chi-square over {valid.sum()} buckets ({method}).",
            }
        )
        effects["token_js"] = js_distance(ref_vec / ref_vec.sum(), live_vec / live_vec.sum())
        effects["tail_rate_live"] = float(live_vec[-1] / total_tokens)
        effects["token_psi"] = psi(ref_vec / ref_vec.sum(), live_vec / live_vec.sum())
        effects["tokens_live"] = int(total_tokens)
    else:
        effects["tail_rate_live"] = float("nan")
        result["notes"].append("Too few tokens for a vocabulary test.")

    length_psi = effects.get("length_psi")
    if length_psi is not None and np.isfinite(length_psi):
        effects["length_material"] = length_psi

    centroid = baseline.embedding(feature.name)
    if centroid is not None and texts:
        sample = [t for t in texts[:5000] if t]
        if sample:
            embeddings = embed_texts(sample, int(info.get("embedding", {}).get("dim", 128)))
            live_centroid = embeddings.mean(axis=0)
            distance = cosine_distance(live_centroid, centroid)
            spread = float(info.get("embedding", {}).get("bootstrap_std", 0.05) or 0.05)
            z = distance / spread
            p_embed = 2 * norm_sf(abs(z))
            effects["embedding_distance"] = distance
            effects["embedding_z"] = z
            result["tests"].append(
                {
                    "name": "embedding_centroid",
                    "statistic": distance,
                    "p_value": p_embed,
                    "note": "Cosine distance to the reference centroid (hashed lexical embeddings).",
                }
            )

    result["score"] = _score_from(
        {
            "token_js": (effects.get("token_js", float("nan")), 0.15),
            "tail_rate": (abs(effects.get("tail_rate_live", 0) - ref_tail_rate) if np.isfinite(effects.get("tail_rate_live", np.nan)) else float("nan"), 0.05),
            "embedding": (effects.get("embedding_distance", float("nan")), 0.10),
            "length_psi": (effects.get("length_psi", float("nan")), thresholds.psi_major),
        }
    )

    parts = []
    if np.isfinite(effects.get("token_js", float("nan"))):
        parts.append(f"vocabulary shift (JS {effects['token_js']:.3f})")
    if np.isfinite(effects.get("tail_rate_live", float("nan"))):
        parts.append(
            f"rare-token share {fmt_pct(ref_tail_rate)} -> {fmt_pct(effects['tail_rate_live'])}"
        )
    if np.isfinite(effects.get("embedding_distance", float("nan"))):
        parts.append(f"embedding distance {effects['embedding_distance']:.3f}")
    if np.isfinite(effects.get("length_psi", float("nan"))):
        parts.append(f"length PSI {effects['length_psi']:.2f}")
    result["interpretation"] = "; ".join(parts) + "." if parts else "No material change detected."
    return result
