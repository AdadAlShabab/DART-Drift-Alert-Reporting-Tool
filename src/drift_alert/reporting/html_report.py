"""Self-contained HTML report: inline CSS + SVG, no external assets."""

from __future__ import annotations

import html
from typing import Any, Sequence

from drift_alert.formatting import fmt_num, fmt_p, fmt_pct, fmt_signed_pct
from drift_alert.reporting.svg import (
    hbar_svg,
    hist_overlay_svg,
    line_svg,
    score_ring_svg,
)

CSS = """
:root{
  --bg:#f5f6f8; --panel:#ffffff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0;
  --accent:#0f766e; --accent-soft:#ccfbf1; --bad:#b91c1c; --bad-soft:#fee2e2;
  --warn:#b45309; --warn-soft:#fef3c7; --ok:#15803d; --ok-soft:#dcfce7;
  --info:#1d4ed8; --info-soft:#dbeafe;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif;
  -webkit-font-smoothing:antialiased}
.num,.tab{font-variant-numeric:tabular-nums}
a{color:var(--accent)}
.wrap{max-width:1140px;margin:0 auto;padding:28px 22px 60px}
.top{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end;justify-content:space-between;
  border-bottom:1px solid var(--line);padding-bottom:16px;margin-bottom:22px}
.eyebrow{font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:600}
h1{font-size:26px;line-height:1.2;margin:4px 0 2px;letter-spacing:-.02em}
h2{font-size:19px;margin:0 0 4px;letter-spacing:-.01em}
h3{font-size:15px;margin:0 0 6px}
.sub{color:var(--muted);font-size:13px;margin:0}
.chips{display:flex;flex-wrap:wrap;gap:6px;justify-content:flex-end}
.chip{background:var(--panel);border:1px solid var(--line);border-radius:999px;
  padding:3px 10px;font-size:11.5px;color:var(--muted)}
.chip b{color:var(--ink);font-weight:600}
section{margin:30px 0}
.sechead{display:flex;flex-wrap:wrap;gap:10px;align-items:baseline;justify-content:space-between;
  margin-bottom:12px}
.lede{color:var(--muted);font-size:13.5px;margin:4px 0 0;max-width:760px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;
  padding:18px 20px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.verdict{display:grid;grid-template-columns:130px 1fr;gap:22px;align-items:start;
  border-left:5px solid var(--line)}
.verdict.retrain{border-left-color:var(--bad);background:linear-gradient(180deg,#fff,#fff7f7)}
.verdict.investigate{border-left-color:var(--warn);background:linear-gradient(180deg,#fff,#fffaf0)}
.verdict.ignore{border-left-color:var(--ok);background:linear-gradient(180deg,#fff,#f6fdf8)}
.verdict h2{font-size:24px;letter-spacing:-.02em}
.verdict .scoreline{display:flex;gap:14px;flex-wrap:wrap;align-items:center;font-size:12.5px;color:var(--muted)}
.reasons{margin:10px 0 0;padding-left:18px}
.reasons li{margin:4px 0}
.actions{margin:14px 0 0;padding:12px 14px;background:#f8fafc;border:1px solid var(--line);
  border-radius:9px}
.actions ol{margin:4px 0 0;padding-left:20px}
.actions li{margin:3px 0;font-size:13.5px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin-top:16px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.kpi .label{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:600}
.kpi .value{font-size:22px;font-weight:650;margin-top:2px;letter-spacing:-.02em}
.kpi .note{font-size:11.5px;color:var(--muted);margin-top:1px}
.dims{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:14px}
.dim{font-size:11.5px;color:var(--muted)}
.dim .track{height:5px;background:#eef2f6;border-radius:999px;margin-top:4px;overflow:hidden}
.dim .fill{height:100%;background:var(--accent);border-radius:999px}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font-size:10.5px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);
  font-weight:600;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:9px 10px;border-bottom:1px solid #eef2f6;vertical-align:top}
tr:last-child td{border-bottom:none}
tr.tone-bad td:first-child{box-shadow:inset 3px 0 0 var(--bad)}
tr.tone-warn td:first-child{box-shadow:inset 3px 0 0 var(--warn)}
tr.tone-info td:first-child{box-shadow:inset 3px 0 0 var(--info)}
.pill{display:inline-flex;align-items:center;gap:5px;font-size:11px;font-weight:600;
  border-radius:999px;padding:2px 8px;white-space:nowrap}
.pill:before{content:"";width:5px;height:5px;border-radius:50%;background:currentColor}
.pill.bad{background:var(--bad-soft);color:var(--bad)}
.pill.warn{background:var(--warn-soft);color:var(--warn)}
.pill.ok{background:var(--ok-soft);color:var(--ok)}
.pill.info{background:var(--info-soft);color:var(--info)}
.pill.muted{background:#f1f5f9;color:var(--muted)}
.badge{display:inline-block;font-size:10.5px;color:var(--muted);background:#f1f5f9;
  border-radius:5px;padding:1px 6px;margin-left:6px;vertical-align:1px}
.muted{color:var(--muted)}
.small{font-size:11.5px}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}
.fcard{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.fcard header{display:flex;gap:8px;align-items:center;justify-content:space-between;margin-bottom:6px}
.fcard .fname{font-weight:650;font-size:14px}
.fcard .interp{font-size:12.5px;color:#334155;margin-top:6px}
.fcard .foot{display:flex;gap:12px;flex-wrap:wrap;font-size:11px;color:var(--muted);margin-top:8px}
.notice{background:#f8fafc;border:1px dashed var(--line);border-radius:9px;padding:10px 12px;
  font-size:12.5px;color:#475569;margin-top:10px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.stack{display:grid;gap:12px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:6px 14px;font-size:13px}
.kv dt{color:var(--muted)}
.kv dd{margin:0;font-weight:600}
footer{margin-top:38px;padding-top:14px;border-top:1px solid var(--line);font-size:11.5px;color:var(--muted)}
ul.plain{margin:6px 0 0;padding-left:18px}
ul.plain li{margin:4px 0}
details summary{cursor:pointer;font-weight:600;font-size:13px}
@media (max-width:760px){.verdict{grid-template-columns:1fr}.two{grid-template-columns:1fr}}
@media print{body{background:#fff}.card,.kpi,.fcard{box-shadow:none}section{break-inside:avoid}}
"""

_TONE = {
    "critical": "bad", "major": "bad", "warn": "warn", "moderate": "warn",
    "minor": "info", "info": "info", "pass": "ok", "none": "ok",
    "statistical_only": "muted", "watch": "muted",
}


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _pill(text: str, kind: str) -> str:
    return f'<span class="pill {kind}">{_e(text)}</span>'


def _status_pill(status: str) -> str:
    return _pill(status.replace("_", " "), _TONE.get(status, "muted"))


def _effect_summary(feature: dict[str, Any]) -> str:
    effects = feature.get("effects") or {}
    kind = feature.get("kind")
    parts = []
    if kind == "numeric":
        if effects.get("psi") is not None:
            parts.append(f"PSI {fmt_num(effects['psi'], 2)}")
        if effects.get("wasserstein_std") is not None:
            parts.append(f"W1 {fmt_num(effects['wasserstein_std'], 2)} SD")
        if effects.get("cohens_d") is not None:
            parts.append(f"d {effects['cohens_d']:+.2f}")
        if effects.get("median_shift_pct") is not None:
            parts.append(f"median {fmt_signed_pct(effects['median_shift_pct'])}")
    elif kind == "categorical":
        if effects.get("psi") is not None:
            parts.append(f"PSI {fmt_num(effects['psi'], 2)}")
        if effects.get("js_distance") is not None:
            parts.append(f"JS {fmt_num(effects['js_distance'], 3)}")
        if effects.get("unseen_rate"):
            parts.append(f"unseen {fmt_pct(effects['unseen_rate'])}")
    elif kind == "text":
        if effects.get("token_js") is not None:
            parts.append(f"token JS {fmt_num(effects['token_js'], 3)}")
        if effects.get("embedding_distance") is not None:
            parts.append(f"cos {fmt_num(effects['embedding_distance'], 3)}")
        if effects.get("length_psi") is not None:
            parts.append(f"len PSI {fmt_num(effects['length_psi'], 2)}")
    return " · ".join(parts) if parts else "—"


def _feature_rows(features: Sequence[dict[str, Any]]) -> str:
    rows = []
    for feature in sorted(features, key=lambda f: (-f["score"], f["feature"])):
        tone = _TONE.get(feature["status"], "muted")
        importance = feature.get("importance")
        description = (
            "<div class='small muted'>" + _e(feature.get("description")) + "</div>"
            if feature.get("description") else ""
        )
        choice = (
            "<div class='muted' style='margin-top:2px'>" + _e(feature.get("test_choice")) + "</div>"
            if feature.get("test_choice") else ""
        )
        rows.append(
            f"<tr class='tone-{tone}'>"
            f"<td><span class='num'><b>{_e(feature['feature'])}</b></span>"
            f"<span class='badge'>{_e(feature.get('kind'))}</span>{description}</td>"
            f"<td class='small'>{_e(feature.get('primary_test') or '—')}{choice}"
            f"<br><span class='muted num'>p {_e(fmt_p(feature.get('primary_p')))} · "
            f"q {_e(fmt_p(feature.get('q_value')))}</span></td>"
            f"<td class='small'>{_e(_effect_summary(feature))}</td>"
            f"<td class='num'>{feature['score']:.0f}</td>"
            f"<td class='num'>{_e(fmt_pct(importance)) if importance else '—'}</td>"
            f"<td>{_status_pill(feature['status'])}</td>"
            "</tr>"
        )
    return "".join(rows)


def _quality_rows(checks: Sequence[dict[str, Any]]) -> str:
    rank = {"critical": 0, "warn": 1, "info": 2, "pass": 3}
    rows = []
    for check in sorted(checks, key=lambda c: (rank.get(c["status"], 4), c["title"])):
        rows.append(
            "<tr class='tone-%s'><td>%s</td><td>%s</td><td class='small mono'>%s</td>"
            "<td class='small'>%s</td></tr>"
            % (
                _TONE.get(check["status"], "muted"),
                _pill(check["status"], _TONE.get(check["status"], "muted")),
                _e(check["title"]),
                _e(check.get("column") or "—"),
                _e(check["detail"]),
            )
        )
    return "".join(rows)


def _feature_cards(features: Sequence[dict[str, Any]], limit: int = 6) -> str:
    selected = [f for f in features if f.get("hist")][:limit]
    cards = []
    for feature in selected:
        hist = feature["hist"]
        chart = hist_overlay_svg(
            hist,
            label_left=fmt_num(hist["edges"][0], 0),
            label_right=fmt_num(hist["edges"][-1], 0),
        )
        cards.append(
            "<div class='fcard'><header><div><span class='fname'>%s</span>"
            "<span class='badge'>%s</span></div>%s</header>%s"
            "<div class='interp'>%s</div>"
            "<div class='foot'><span>score <b>%s</b></span><span>%s</span>"
            "<span>n live %s</span></div></div>"
            % (
                _e(feature["feature"]),
                _e(feature.get("kind")),
                _status_pill(feature["status"]),
                chart,
                _e(feature.get("interpretation")),
                _e(f"{feature['score']:.0f}"),
                _e(_effect_summary(feature)),
                _e(f"{feature.get('n_live', 0):,}"),
            )
        )
    return "".join(cards)


def render_html(report: dict[str, Any]) -> str:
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
    decision = verdict["decision"]

    model_available = bool(model.get("available"))
    prediction = model.get("prediction_drift") or {}
    estimated = model.get("estimated_performance") or {}
    labels = model.get("label_analysis") or {}
    domain = multivariate.get("domain") or {}
    pca = multivariate.get("pca") or {}
    correlation = multivariate.get("correlation") or {}
    stale = next((c for c in quality["checks"] if c["id"] == "quality.stale_feed"), None)

    dims = verdict.get("dimension_scores", {})
    dim_html = "".join(
        "<div class='dim'><div>%s <b class='num'>%s</b></div><div class='track'>"
        "<div class='fill' style='width:%s%%;background:%s'></div></div></div>"
        % (
            _e(name.capitalize()),
            _e(f"{value:.0f}"),
            _e(f"{value:.0f}"),
            "#b91c1c" if value >= 65 else "#b45309" if value >= 35 else "#15803d",
        )
        for name, value in dims.items()
    )

    kpis = [
        (
            "Features drifted",
            f"{verdict['n_features_significant']} / {verdict['n_features_tested']}",
            f"{verdict['n_features_material']} material after effect-size gating",
        ),
        (
            "Domain AUC",
            fmt_num(domain.get("auc"), 2),
            (
                f"95% CI {domain['auc_ci'][0]:.2f}–{domain['auc_ci'][1]:.2f}"
                if domain.get("available") and domain.get("auc_ci")
                else "not available"
            ),
        ),
        (
            "Prediction PSI",
            fmt_num(prediction.get("psi"), 2),
            "output distribution vs training" if prediction else "no model predictions",
        ),
        (
            "Est. accuracy",
            fmt_pct(estimated.get("estimated_accuracy")),
            (
                f"label-free, vs {fmt_pct(estimated.get('reference_accuracy'))} reference"
                if estimated
                else "needs reference labels"
            ),
        ),
        (
            "Delayed labels",
            fmt_pct(labels.get("coverage")) if labels.get("available") else "n/a",
            (
                f"accuracy {fmt_pct(labels.get('metrics', {}).get('accuracy'))} on labeled rows"
                if labels.get("available")
                else "none received yet"
            ),
        ),
        (
            "Feed age",
            f"{fmt_num(stale.get('value'), 1)} h" if stale else "n/a",
            "vs freshness budget" if stale else "no timestamp column",
        ),
    ]
    kpi_html = "".join(
        "<div class='kpi'><div class='label'>%s</div><div class='value num'>%s</div>"
        "<div class='note'>%s</div></div>" % (_e(a), _e(b), _e(c))
        for a, b, c in kpis
    )

    reasons_html = "".join(f"<li>{_e(r)}</li>" for r in verdict["reasons"])
    actions_html = "".join(f"<li>{_e(a)}</li>" for a in verdict["actions"])
    narrative_html = "".join(f"<li>{_e(n)}</li>" for n in verdict["narrative"])

    charts_html = _feature_cards(features)
    feature_table = _feature_rows(features)
    quality_table = _quality_rows(quality["checks"])

    domain_section = "<p class='muted'>Not available for this baseline.</p>"
    if domain.get("available"):
        drivers = hbar_svg(domain.get("top_drivers", []))
        domain_section = (
            "<div class='two'><div><dl class='kv'>"
            "<dt>Separation AUC</dt><dd class='num'>%.3f <span class='muted small'>"
            "(95%% CI %.3f–%.3f)</span></dd>"
            "<dt>Verdict</dt><dd>%s</dd>"
            "<dt>Rows</dt><dd class='num'>%s reference / %s live</dd></dl>"
            "<p class='small muted' style='margin-top:10px'>%s</p></div>"
            "<div><h3 style='font-size:12px;color:#64748b'>Features driving separation</h3>%s</div></div>"
            % (
                domain["auc"], domain["auc_ci"][0], domain["auc_ci"][1],
                _pill("strong" if domain.get("strong") else "notable" if domain.get("notable") else "no",
                      "bad" if domain.get("strong") else "warn" if domain.get("notable") else "ok"),
                f"{domain['n_reference']:,}", f"{domain['n_live']:,}",
                _e(domain.get("explanation", "")),
                drivers,
            )
        )

    pca_section = "<p class='muted'>Not available for this baseline.</p>"
    if pca.get("available"):
        pca_section = (
            "<dl class='kv'><dt>Error ratio (live / reference)</dt><dd class='num'>%s</dd>"
            "<dt>KS p-value</dt><dd class='num'>%s</dd>"
            "<dt>Components</dt><dd class='num'>%s (%.0f%% variance)</dd></dl>"
            "<p class='small muted' style='margin-top:8px'>%s</p>"
            % (
                fmt_num(pca.get("ratio"), 2),
                fmt_p(pca.get("p_value")),
                _e(pca.get("n_components")),
                float(pca.get("explained_variance") or 0) * 100,
                _e(pca.get("explanation", "")),
            )
        )

    corr_section = "<p class='muted'>Not available for this baseline.</p>"
    if correlation.get("available"):
        pair_rows = "".join(
            "<tr><td class='mono small'>%s ↔ %s</td><td class='num'>%.2f</td><td class='num'>%.2f</td>"
            "<td class='num'>%+.2f</td><td class='num'>%s</td></tr>"
            % (
                _e(p["pair"][0]), _e(p["pair"][1]), p["reference"], p["live"], p["delta"],
                _e(fmt_p(p.get("p_value"))),
            )
            for p in correlation.get("top_pairs", [])[:5]
        )
        corr_section = (
            "<p class='small'>Mean |Δρ| <b class='num'>%.3f</b>, max <b class='num'>%.3f</b> · "
            "<b>%s</b> pair(s) significant after FDR.</p>"
            "<table><thead><tr><th>Pair</th><th>Reference ρ</th><th>Live ρ</th><th>Δ</th>"
            "<th>p</th></tr></thead><tbody>%s</tbody></table>"
            % (
                correlation.get("mean_abs_delta", 0),
                correlation.get("max_abs_delta", 0),
                correlation.get("n_pairs_significant", 0),
                pair_rows,
            )
        )

    prediction_section = "<p class='muted'>No predictions available for this batch.</p>"
    if prediction:
        chart = hist_overlay_svg(prediction.get("hist"))
        rate = prediction.get("rate") or {}
        prediction_section = (
            "%s<dl class='kv' style='margin-top:8px'>"
            "<dt>PSI</dt><dd class='num'>%s</dd>"
            "<dt>KS</dt><dd class='num'>%.3f (p %s)</dd>"
            "<dt>Mean score</dt><dd class='num'>%s → %s</dd>"
            "<dt>Positive rate @ %s</dt><dd class='num'>%s → %s</dd></dl>"
            % (
                chart,
                fmt_num(prediction.get("psi"), 2),
                prediction.get("ks_d") or 0,
                fmt_p(prediction.get("p_value")),
                fmt_num(prediction.get("mean_reference"), 3),
                fmt_num(prediction.get("mean_live"), 3),
                fmt_num(prediction.get("threshold"), 2),
                fmt_pct(rate.get("reference")),
                fmt_pct(rate.get("live")),
            )
        )

    if estimated and estimated.get("method") == "CBPE":
        perf_section = (
            "<dl class='kv'>"
            "<dt>Reference accuracy</dt><dd class='num'>%s</dd>"
            "<dt>Estimated accuracy</dt><dd class='num'>%s <span class='muted small'>"
            "(95%% CI %s–%s)</span></dd>"
            "<dt>Estimated drop</dt><dd class='num'>%s pts <span class='muted small'>"
            "(CI %s to %s)</span></dd>"
            "<dt>Estimated Brier</dt><dd class='num'>%s</dd>"
            "<dt>Calibration coverage</dt><dd class='num'>%s</dd></dl>"
            "<p class='notice'>CBPE assumes the reference confidence → correctness relationship "
            "still holds (covariate shift, no concept drift). Treat it as directional.</p>"
            % (
                fmt_pct(estimated.get("reference_accuracy")),
                fmt_pct(estimated.get("estimated_accuracy")),
                fmt_pct(estimated["accuracy_ci"][0]), fmt_pct(estimated["accuracy_ci"][1]),
                fmt_num((estimated.get("accuracy_drop") or 0) * 100, 1),
                fmt_num((estimated.get("accuracy_drop_ci") or [0, 0])[0] * 100, 1),
                fmt_num((estimated.get("accuracy_drop_ci") or [0, 0])[1] * 100, 1),
                fmt_num(estimated.get("estimated_brier"), 3),
                fmt_pct(estimated.get("coverage")),
            )
        )
    elif estimated and estimated.get("method") == "DLE":
        perf_section = (
            "<dl class='kv'><dt>Reference MAE</dt><dd class='num'>%s</dd>"
            "<dt>Estimated MAE</dt><dd class='num'>%s <span class='muted small'>(CI %s–%s)</span></dd>"
            "<dt>Ratio</dt><dd class='num'>%s×</dd></dl>"
            "<p class='notice'>DLE assumes the reference error model (loss | prediction) is stable.</p>"
            % (
                fmt_num(estimated.get("reference_mae"), 3),
                fmt_num(estimated.get("estimated_mae"), 3),
                fmt_num(estimated["mae_ci"][0], 3), fmt_num(estimated["mae_ci"][1], 3),
                fmt_num(estimated.get("mae_ratio"), 2),
            )
        )
    else:
        perf_section = "<p class='muted'>No reference labels/calibration - performance was not estimated.</p>"

    label_section = "<p class='muted'>No labels in this batch (delayed labels not received yet).</p>"
    if labels.get("available"):
        metrics = labels.get("metrics", {})
        comparison = labels.get("comparison") or {}
        label_section = (
            "<dl class='kv'><dt>Label coverage</dt><dd class='num'>%s (%s rows, delay %sd)</dd>"
            "<dt>Accuracy</dt><dd class='num'>%s</dd>"
            "<dt>AUC</dt><dd class='num'>%s</dd>"
            "<dt>Brier</dt><dd class='num'>%s</dd>"
            "<dt>Accuracy vs reference</dt><dd class='num'>%s (p %s)</dd></dl>"
            % (
                fmt_pct(labels.get("coverage")),
                _e(f"{labels.get('n_labeled', 0):,}"),
                _e(labels.get("delay_days", 0)),
                fmt_pct(metrics.get("accuracy")),
                fmt_num(metrics.get("auc"), 3),
                fmt_num(metrics.get("brier"), 3),
                fmt_signed_pct(comparison.get("accuracy_diff"))
                if comparison.get("accuracy_diff") is not None else "n/a",
                fmt_p(comparison.get("p_value")),
            )
        )
        for note in labels.get("notes", []):
            label_section += f"<p class='notice'>{_e(note)}</p>"

    importance_rows = "".join(
        "<tr><td>%s</td><td class='num'>%s</td><td class='num'>%s</td>"
        "<td><div class='track' style='height:5px;background:#eef2f6;border-radius:9px'>"
        "<div style='height:100%%;width:%s%%;background:#0f766e;border-radius:9px'></div></div></td></tr>"
        % (
            _e(driver["feature"]),
            _e(fmt_pct(driver.get("importance"))),
            _e(f"{driver['score']:.0f}"),
            _e(f"{driver.get('share', 0):.0f}"),
        )
        for driver in univariate.get("top_drivers", [])[:6]
    )

    timeline_html = ""
    if report.get("timeline"):
        timeline_html = line_svg(
            report["timeline"], threshold=thresholds.get("psi_major", 0.25)
        )

    warnings_html = ""
    if report.get("warnings"):
        warnings_html = (
            "<div class='notice'><b>Run notes.</b><ul class='plain'>"
            + "".join(f"<li>{_e(w)}</li>" for w in report["warnings"])
            + "</ul></div>"
        )

    alert = report.get("alert") or {}
    alert_note = ""
    if alert.get("sent"):
        alert_note = f"Alert delivered via {alert.get('channel')}."
    elif alert.get("dry_run"):
        alert_note = "Alert not delivered: dry-run mode."
    elif alert.get("reason"):
        alert_note = f"Alert not delivered: {alert['reason']}."

    threshold_rows = "".join(
        f"<tr><td class='mono small'>{_e(k)}</td><td class='num'>{_e(v)}</td></tr>"
        for k, v in thresholds.items()
    )

    model_section = ""
    if model_available:
        model_section = f"""
        <div class="grid2">
          <div class="card">
            <h3>Prediction drift</h3>
            {prediction_section}
          </div>
          <div class="card">
            <h3>Estimated performance (no labels)</h3>
            {perf_section}
            <h3 style="margin-top:18px">Real metrics (delayed labels)</h3>
            {label_section}
          </div>
        </div>
        <div class="card" style="margin-top:14px">
          <h3>Feature-importance-weighted drift</h3>
          <p class="lede">Drift in a feature the model barely uses is down-weighted. Share is the
          feature's part of the total weighted drift score.</p>
          <table><thead><tr><th>Feature</th><th>Importance</th><th>Drift score</th><th>Share</th></tr></thead>
          <tbody>{importance_rows}</tbody></table>
        </div>
        """

    rows_label = f"{run.get('live_rows', 0):,}"

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(dataset.get('name'))} - DART</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div>
      <div class="eyebrow">DART — Drift Alert Reporting Tool</div>
      <h1>{_e(dataset.get('name'))}</h1>
      <p class="sub">{_e(dataset.get('description') or '')} &middot; generated {_e(report.get('generated_at'))}</p>
    </div>
    <div class="chips">
      <span class="chip">baseline <b>v{_e(baseline.get('version'))}</b></span>
      <span class="chip">model <b>{_e(baseline.get('model_version') or 'n/a')}</b></span>
      <span class="chip">rows <b>{_e(rows_label)}</b></span>
      <span class="chip">FDR <b>{_e(thresholds.get('fdr'))}</b></span>
      <span class="chip">runtime <b>{_e(run.get('duration_seconds'))}s</b></span>
    </div>
  </header>

  <section>
    <div class="card verdict {decision}">
      <div>{score_ring_svg(verdict['overall_score'], decision)}</div>
      <div>
        <div class="eyebrow" style="color:{'#b91c1c' if decision == 'retrain' else '#b45309' if decision == 'investigate' else '#15803d'}">
          Recommendation
        </div>
        <h2>{_e(verdict['headline'])}</h2>
        <div class="scoreline">
          <span>Composite drift score <b class="num">{verdict['overall_score']:.0f}/100</b></span>
          <span>{_e(verdict['n_features_significant'])} significant / {_e(verdict['n_features_material'])} material features</span>
          <span>{_e(alert_note)}</span>
        </div>
        <ul class="reasons">{reasons_html}</ul>
        <div class="dims">{dim_html}</div>
        <div class="actions"><b>Recommended actions</b><ol>{actions_html}</ol></div>
      </div>
    </div>
    <div class="kpis">{kpi_html}</div>
  </section>

  <section>
    <div class="sechead"><div><h2>What changed</h2>
      <p class="lede">Only effects that are both statistically significant (after FDR control) and
      materially large are listed here. Full tables below.</p></div></div>
    <div class="card"><ul class="plain">{narrative_html}</ul>
      {warnings_html}
    </div>
  </section>

  <section>
    <div class="sechead"><div><h2>Data quality &amp; schema</h2>
      <p class="lede">These gates run before any statistics; a broken feed makes drift numbers
      meaningless. Score {quality.get('score', 0):.0f}/100.</p></div>
      <div>{_pill(f"{quality['counts']['critical']} critical · {quality['counts']['warn']} warn", 'bad' if quality['counts']['critical'] else 'warn' if quality['counts']['warn'] else 'ok')}</div>
    </div>
    <div class="card" style="padding:6px 10px">
      <table><thead><tr><th>Status</th><th>Check</th><th>Column</th><th>Detail</th></tr></thead>
      <tbody>{quality_table}</tbody></table>
    </div>
  </section>

  <section>
    <div class="sechead"><div><h2>Feature drift</h2>
      <p class="lede">{univariate.get('n_tested', 0)} features tested; {univariate.get('n_significant', 0)}
      significant at Benjamini-Hochberg FDR {thresholds.get('fdr')}; {univariate.get('n_material', 0)}
      also pass the effect-size gate. Weighted score {univariate.get('weighted_score', 0):.0f}/100.</p></div>
    </div>
    <div class="grid2">{charts_html}</div>
    <div class="card" style="margin-top:14px;padding:6px 10px">
      <table><thead><tr><th>Feature</th><th>Primary test</th><th>Effect size</th>
      <th>Score</th><th>Importance</th><th>Status</th></tr></thead>
      <tbody>{feature_table}</tbody></table>
    </div>
    <p class="small muted" style="margin-top:8px">Effect sizes: PSI = population stability index;
    W1 = Wasserstein distance in pooled SD; d = Cohen's d; JS = Jensen-Shannon distance;
    cosine = hashed-embedding centroid distance. q = BH-adjusted p-value.</p>
  </section>

  <section>
    <div class="sechead"><div><h2>Multivariate drift</h2>
      <p class="lede">Catches joint changes that per-feature tests miss.</p></div></div>
    <div class="grid2">
      <div class="card"><h3>Domain classifier</h3>{domain_section}</div>
      <div class="stack">
        <div class="card"><h3>PCA reconstruction error</h3>{pca_section}</div>
        <div class="card"><h3>Correlation structure</h3>{corr_section}</div>
      </div>
    </div>
  </section>

  {('<section><div class="sechead"><div><h2>Model-centric drift</h2><p class="lede">Prediction shift, label-free performance estimate and delayed-label truth.</p></div></div>' + model_section + '</section>') if model_available else ''}

  {('<section><div class="sechead"><div><h2>When did it start?</h2><p class="lede">Prediction PSI per day against the training distribution.</p></div></div><div class="card">' + timeline_html + '</div></section>') if timeline_html else ''}

  <section>
    <div class="sechead"><div><h2>Method &amp; limitations</h2>
      <p class="lede">Everything needed to interpret or challenge the numbers above.</p></div></div>
    <div class="card">
      <details open>
        <summary>Statistical choices</summary>
        <ul class="plain small">
          <li>One <b>primary</b> p-value per feature (numeric: two-sample KS; categorical:
          chi-square or Monte-Carlo chi-square when expected counts &lt; 5; text: token-frequency
          chi-square). Benjamini-Hochberg is applied across those primary p-values only.</li>
          <li>Reference distributions come from quantile sketches (2,001 points), so KS is accurate
          to about 1/2001 in the CDF and p-values use the original reference sample size.</li>
          <li>A feature is only <b>material</b> when an effect size crosses a practical threshold
          (PSI ≥ 0.10, or W1 ≥ 0.10 pooled SD, etc.). A large sample makes trivia significant;
          it does not make it important.</li>
          <li>Label-free accuracy (CBPE) maps live confidence quantiles onto reference reliability
          bins; it assumes calibration is stable. Labels, when they arrive, override the estimate.</li>
          <li>Domain-classifier AUC is cross-validated on a held-out split and bootstrapped for a
          95% confidence interval; per-feature permutation importance explains the separation.</li>
        </ul>
      </details>
      <details style="margin-top:10px">
        <summary>Thresholds used for this run</summary>
        <table style="max-width:520px;margin-top:8px"><tbody>{threshold_rows}</tbody></table>
      </details>
      <details style="margin-top:10px">
        <summary>Notes and sample sizes</summary>
        <ul class="plain small">
          <li>Live batch: {run.get('live_rows', 0):,} rows analyzed
          {('(sampled from a larger batch)' if run.get('sampled') else '')}; reference:
          {baseline.get('row_count', 0):,} rows.</li>
          <li>Window: {_e((run.get('window') or {}).get('start', 'n/a'))} →
          {_e((run.get('window') or {}).get('end', 'n/a'))}.</li>
          <li>Baseline hash {_e(str(baseline.get('data_hash'))[:16])}; artifact
          {_e(str(baseline.get('artifact_sha256'))[:16])}.</li>
          <li>Text embeddings are deterministic hashed bag-of-words vectors, not semantic
          embeddings; interpret the distance as lexical, not topical.</li>
        </ul>
      </details>
    </div>
  </section>

  <footer>
    DART — Drift Alert Reporting Tool v{_e(report.get('tool_version'))} · config {_e(run.get('config_path') or 'n/a')} ·
    source {_e(run.get('source'))} · generated {_e(report.get('generated_at'))}.
    All numbers are reproducible from the baseline artifact and the live batch.
  </footer>
</div>
</body>
</html>"""
    return html_doc
