"""Terminal summary printed by ``drift report`` and ``drift demo``."""

from __future__ import annotations

from typing import Any

from drift_alert.formatting import fmt_num, fmt_pct

WIDTH = 78


def _rule(char: str = "-") -> str:
    return char * WIDTH


def render_console(report: dict[str, Any], paths: dict[str, str] | None = None) -> str:
    verdict = report.get("verdict", {})
    dataset = report.get("dataset", {})
    quality = report.get("quality", {})
    uni = report.get("univariate", {})
    model = report.get("model_centric", {})
    multi = report.get("multivariate", {})
    baseline = report.get("baseline", {})
    threshold = report.get("thresholds", {})

    decision = str(verdict.get("decision", "?")).upper()
    lines = [
        _rule("="),
        f" DART - Drift Alert Reporting Tool  |  {dataset.get('name', '-')}",
        _rule("="),
        f" Decision      : {decision}  ({verdict.get('headline', '')})",
        f" Drift score   : {verdict.get('overall_score', 0):.0f}/100"
        f"   (retrain >= {fmt_num(threshold.get('overall_retrain'), 0)}, "
        f"investigate >= {fmt_num(threshold.get('overall_investigate'), 0)})",
        f" Baseline      : v{baseline.get('version')}  model {baseline.get('model_version')}"
        f"  hash {str(baseline.get('data_hash'))[:10]}",
        f" Live rows     : {report.get('run', {}).get('live_rows', 0):,}"
        f"   window {report.get('run', {}).get('window', {}).get('start', 'n/a')}"
        f" -> {report.get('run', {}).get('window', {}).get('end', 'n/a')}",
        "",
        " Why:",
    ]
    for reason in verdict.get("reasons", [])[:3]:
        lines.append(f"   - {reason}")
    if verdict.get("narrative"):
        lines.extend(["", " What changed:"])
        for item in verdict["narrative"][:5]:
            lines.append(f"   - {str(item).replace('`', '')}")

    lines.extend(
        [
            "",
            " Signals",
            _rule(),
            f"   schema/quality : {quality.get('counts', {}).get('critical', 0)} critical, "
            f"{quality.get('counts', {}).get('warn', 0)} warn  (score {quality.get('score', 0):.0f})",
            f"   univariate     : {uni.get('n_significant', 0)} significant / {uni.get('n_tested', 0)} tested, "
            f"weighted score {uni.get('weighted_score', 0):.0f}",
            f"   multivariate   : domain AUC "
            f"{fmt_num((multi.get('domain') or {}).get('auc'), 2)}, score {multi.get('score', 0):.0f}",
            f"   model          : prediction PSI "
            f"{fmt_num((model.get('prediction_drift') or {}).get('psi'), 2)}, score {model.get('score', 0):.0f}",
        ]
    )
    estimated = model.get("estimated_performance") or {}
    if estimated.get("estimated_accuracy") is not None:
        lines.append(
            f"   est. accuracy  : {fmt_pct(estimated['estimated_accuracy'])} "
            f"(95% CI {fmt_pct(estimated['accuracy_ci'][0])}-{fmt_pct(estimated['accuracy_ci'][1])})"
            f" vs {fmt_pct(estimated.get('reference_accuracy'))} reference"
        )
    labels = model.get("label_analysis") or {}
    if labels.get("available"):
        metrics = labels.get("metrics", {})
        lines.append(
            f"   delayed labels : {labels.get('n_labeled', 0):,} rows "
            f"({fmt_pct(labels.get('coverage'))}), accuracy {fmt_pct(metrics.get('accuracy'))}, "
            f"AUC {fmt_num(metrics.get('auc'), 2)}"
        )

    top = uni.get("top_drivers", [])[:5]
    if top:
        lines.extend(["", " Top drift drivers", _rule()])
        for driver in top:
            lines.append(
                f"   {driver['feature']:<24} score {driver['score']:>5.0f}   "
                f"share {driver['share']:>4.0f}%   importance {fmt_pct(driver.get('importance'))}"
            )

    actions = verdict.get("actions", [])
    if actions:
        lines.extend(["", " Recommended actions", _rule()])
        for action in actions[:5]:
            lines.append(f"   {action}")

    if paths:
        lines.extend(["", " Outputs", _rule()])
        for kind, path in paths.items():
            lines.append(f"   {kind:<5} {path}")

    alert = report.get("alert") or {}
    if alert:
        if alert.get("sent"):
            lines.append(f"\n Alert delivered via {alert.get('channel')} ({alert.get('detail')})")
        elif alert.get("dry_run"):
            lines.append("\n Alert: dry-run (set alerts.dry_run=false or pass --send-alerts to deliver).")
        elif alert.get("reason"):
            lines.append(f"\n Alert: not sent - {alert['reason']}")

    if report.get("warnings"):
        lines.extend(["", " Notes", _rule()])
        lines.extend(f"   - {w}" for w in report["warnings"][:4])
    lines.append(_rule("="))
    return "\n".join(lines)
