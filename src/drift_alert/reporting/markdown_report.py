"""Markdown report for tickets, PR comments and plain-text archives."""

from __future__ import annotations

from typing import Any, Sequence

from drift_alert.formatting import fmt_num, fmt_p, fmt_pct, fmt_signed_pct


def _effect(feature: dict[str, Any]) -> str:
    effects = feature.get("effects") or {}
    kind = feature.get("kind")
    if kind == "numeric":
        parts = [
            f"PSI {fmt_num(effects.get('psi'), 2)}",
            f"W1 {fmt_num(effects.get('wasserstein_std'), 2)} SD",
            f"d {effects.get('cohens_d'):+.2f}" if effects.get("cohens_d") is not None else "d n/a",
        ]
    elif kind == "categorical":
        parts = [
            f"PSI {fmt_num(effects.get('psi'), 2)}",
            f"JS {fmt_num(effects.get('js_distance'), 3)}",
            f"unseen {fmt_pct(effects.get('unseen_rate'))}",
        ]
    else:
        parts = [
            f"token JS {fmt_num(effects.get('token_js'), 3)}",
            f"cos {fmt_num(effects.get('embedding_distance'), 3)}",
        ]
    return ", ".join(parts)


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    return "\n".join(lines)


def render_markdown(report: dict[str, Any]) -> str:
    verdict = report["verdict"]
    dataset = report["dataset"]
    run = report["run"]
    baseline = report["baseline"]
    quality = report["quality"]
    univariate = report["univariate"]
    multivariate = report["multivariate"]
    model = report["model_centric"]
    thresholds = report["thresholds"]
    features = univariate["features"]
    decision = verdict["decision"].upper()

    lines = [
        f"# DART — {dataset.get('name')}",
        "",
        f"**Decision: {decision}** · composite score **{verdict['overall_score']:.0f}/100** · "
        f"{verdict['headline']}",
        "",
        f"Generated {report.get('generated_at')} · baseline v{baseline.get('version')} "
        f"(model {baseline.get('model_version') or 'n/a'}) · "
        f"{run.get('live_rows', 0):,} live rows · FDR {thresholds.get('fdr')}",
        "",
        "## Why",
        "",
    ]
    lines.extend(f"- {reason}" for reason in verdict["reasons"])
    lines.extend(["", "### What changed", ""])
    if verdict.get("narrative"):
        lines.extend(f"- {item.replace('`', '')}" for item in verdict["narrative"])
    else:
        lines.append("- Nothing material changed.")

    lines.extend(["", "## Signal summary", ""])
    dims = verdict.get("dimension_scores", {})
    lines.append(
        _table(
            ["Dimension", "Score", "Detail"],
            [
                ["Schema / quality", f"{dims.get('quality', 0):.0f}",
                 f"{quality['counts']['critical']} critical, {quality['counts']['warn']} warnings"],
                ["Univariate", f"{dims.get('univariate', 0):.0f}",
                 f"{univariate['n_significant']}/{univariate['n_tested']} significant, "
                 f"{univariate['n_material']} material"],
                ["Multivariate", f"{dims.get('multivariate', 0):.0f}",
                 f"domain AUC {fmt_num((multivariate.get('domain') or {}).get('auc'), 2)}"],
                ["Model", f"{dims.get('model', 0):.0f}",
                 f"prediction PSI {fmt_num((model.get('prediction_drift') or {}).get('psi'), 2)}"],
            ],
        )
    )

    lines.extend(["", "## Data quality & schema", ""])
    lines.append(
        _table(
            ["Status", "Check", "Column", "Detail"],
            [
                [check["status"], check["title"], check.get("column") or "—", check["detail"]]
                for check in sorted(
                    quality["checks"],
                    key=lambda c: ({"critical": 0, "warn": 1, "info": 2, "pass": 3}[c["status"]], c["title"]),
                )
            ],
        )
    )

    lines.extend(["", "## Feature drift", ""])
    lines.append(
        _table(
            ["Feature", "Type", "Test", "p", "q (FDR)", "Effect size", "Score", "Status"],
            [
                [
                    feature["feature"],
                    feature.get("kind"),
                    feature.get("primary_test") or "—",
                    fmt_p(feature.get("primary_p")),
                    fmt_p(feature.get("q_value")),
                    _effect(feature),
                    f"{feature['score']:.0f}",
                    feature["status"],
                ]
                for feature in sorted(features, key=lambda f: -f["score"])
            ],
        )
    )
    for feature in sorted(features, key=lambda f: -f["score"])[:5]:
        lines.append(f"- **{feature['feature']}** — {feature.get('interpretation')}")

    chosen = [f for f in features if f.get("test_choice")]
    if chosen:
        lines.extend(["", "### Test selection", ""])
        lines.extend(
            f"- `{f['feature']}` — {f['test_choice']}" for f in chosen
        )

    lines.extend(["", "## Multivariate", ""])
    domain = multivariate.get("domain") or {}
    if domain.get("available"):
        drivers = ", ".join(
            f"{d['feature']} ({fmt_pct(d['importance'])})" for d in domain.get("top_drivers", [])[:4]
        )
        lines.append(
            f"- Domain classifier AUC **{domain['auc']:.3f}** "
            f"(95% CI {domain['auc_ci'][0]:.3f}–{domain['auc_ci'][1]:.3f}); drivers: {drivers}."
        )
    pca = multivariate.get("pca") or {}
    if pca.get("available"):
        lines.append(
            f"- PCA reconstruction error ratio {fmt_num(pca.get('ratio'), 2)} "
            f"(KS p {fmt_p(pca.get('p_value'))})."
        )
    corr = multivariate.get("correlation") or {}
    if corr.get("available"):
        lines.append(
            f"- Correlation structure: mean |Δρ| {fmt_num(corr.get('mean_abs_delta'), 3)}, "
            f"max {fmt_num(corr.get('max_abs_delta'), 3)}, "
            f"{corr.get('n_pairs_significant')} pair(s) significant after FDR."
        )

    if model.get("available"):
        lines.extend(["", "## Model-centric", ""])
        prediction = model.get("prediction_drift") or {}
        lines.append(
            f"- Prediction drift: PSI {fmt_num(prediction.get('psi'), 2)}, "
            f"KS p {fmt_p(prediction.get('p_value'))}, "
            f"mean {fmt_num(prediction.get('mean_reference'), 3)} → "
            f"{fmt_num(prediction.get('mean_live'), 3)}."
        )
        rate = prediction.get("rate") or {}
        if rate:
            lines.append(
                f"- Predicted positive rate {fmt_pct(rate.get('reference'))} → "
                f"{fmt_pct(rate.get('live'))} (Δ {fmt_signed_pct(rate.get('diff'))})."
            )
        estimated = model.get("estimated_performance") or {}
        if estimated.get("estimated_accuracy") is not None:
            lines.append(
                f"- Label-free accuracy estimate **{fmt_pct(estimated['estimated_accuracy'])}** "
                f"(95% CI {fmt_pct(estimated['accuracy_ci'][0])}–{fmt_pct(estimated['accuracy_ci'][1])}) "
                f"vs {fmt_pct(estimated.get('reference_accuracy'))} reference; drop "
                f"{fmt_num((estimated.get('accuracy_drop') or 0) * 100, 1)} pts "
                f"(CI {fmt_num((estimated.get('accuracy_drop_ci') or [0, 0])[0] * 100, 1)} to "
                f"{fmt_num((estimated.get('accuracy_drop_ci') or [0, 0])[1] * 100, 1)})."
            )
        labels = model.get("label_analysis") or {}
        if labels.get("available"):
            metrics = labels.get("metrics", {})
            lines.append(
                f"- Delayed labels: {labels['n_labeled']:,} rows ({fmt_pct(labels['coverage'])}), "
                f"accuracy {fmt_pct(metrics.get('accuracy'))}, AUC {fmt_num(metrics.get('auc'), 3)}."
            )
        if univariate.get("top_drivers"):
            lines.extend(["", "### Importance-weighted drift", ""])
            lines.append(
                _table(
                    ["Feature", "Importance", "Drift score", "Share of drift"],
                    [
                        [d["feature"], fmt_pct(d.get("importance")), f"{d['score']:.0f}", f"{d.get('share', 0):.0f}%"]
                        for d in univariate["top_drivers"]
                    ],
                )
            )

    if report.get("timeline"):
        lines.extend(["", "## Drift timeline", ""])
        lines.append(
            _table(
                ["Bucket", "Rows", "Prediction PSI", "Top feature PSI"],
                [
                    [
                        entry["label"],
                        f"{entry['rows']:,}",
                        fmt_num(entry.get("prediction_psi"), 2),
                        (
                            f"{entry['feature']}: {fmt_num(entry.get('feature_psi'), 2)}"
                            if entry.get("feature") else "—"
                        ),
                    ]
                    for entry in report["timeline"]
                ],
            )
        )

    lines.extend(["", "## Recommended actions", ""])
    lines.extend(f"{i}. {action}" for i, action in enumerate(verdict["actions"], start=1))

    lines.extend(
        [
            "",
            "## Method notes",
            "",
            "- One primary p-value per feature; Benjamini-Hochberg FDR applied across features.",
            "- Effect sizes are reported next to p-values; materiality is gated on effect size, not significance.",
            "- Reference distributions come from 2,001-point quantile sketches; the raw training data is not required.",
            "- CBPE label-free estimates assume stable calibration (covariate shift), not concept stability.",
            "- Text embeddings are hashed lexical vectors, not semantic embeddings.",
            "",
            f"_DART — Drift Alert Reporting Tool v{report.get('tool_version')} · baseline hash "
            f"{str(baseline.get('data_hash'))[:16]} · config {run.get('config_path') or 'n/a'}_",
        ]
    )
    if report.get("warnings"):
        lines.extend(["", "### Run notes", ""])
        lines.extend(f"- {warning}" for warning in report["warnings"])
    return "\n".join(lines) + "\n"
