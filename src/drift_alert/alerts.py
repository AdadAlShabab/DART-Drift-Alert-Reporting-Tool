"""Alert delivery: Slack, Discord, ntfy, generic webhook and email.

Alerts are dry-run by default. Failures are returned, never raised, so a broken
webhook cannot take down a nightly report.
"""

from __future__ import annotations

import json
import os
import smtplib
import urllib.error
import urllib.request
from email.message import EmailMessage
from typing import Any

from drift_alert.config import AlertConfig, DriftConfig

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}


def alert_title(report: dict[str, Any]) -> str:
    verdict = report.get("verdict", {})
    return (
        f"[{verdict.get('decision', 'unknown').upper()}] {report.get('dataset', {}).get('name', 'drift')} "
        f"drift score {verdict.get('overall_score', 0):.0f}/100"
    )


def alert_text(report: dict[str, Any], report_paths: dict[str, str] | None = None) -> str:
    verdict = report.get("verdict", {})
    lines = [alert_title(report), ""]
    if verdict.get("reasons"):
        lines.extend(f"- {reason}" for reason in verdict["reasons"][:3])
    lines.append("")
    for item in verdict.get("narrative", [])[:4]:
        lines.append("- " + str(item).replace("`", ""))
    quality = report.get("quality", {}).get("counts", {})
    lines.append("")
    lines.append(
        f"Features: {verdict.get('n_features_significant', 0)} significant / "
        f"{verdict.get('n_features_tested', 0)} tested; quality: "
        f"{quality.get('critical', 0)} critical, {quality.get('warn', 0)} warnings."
    )
    if report_paths and report_paths.get("html"):
        lines.append(f"Report: {report_paths['html']}")
    return "\n".join(lines)


def _post_json(url: str, payload: dict[str, Any], timeout: int = 10) -> tuple[bool, str]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 300, f"HTTP {response.status}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, str(exc)


def _send_email(config: AlertConfig, subject: str, body: str) -> tuple[bool, str]:
    password = os.environ.get(config.smtp_password_env, "")
    if not config.smtp_host or not config.email_to:
        return False, "email channel needs smtp_host and email_to"
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = config.email_from or config.smtp_user or "drift-alert@localhost"
    message["To"] = ", ".join(config.email_to)
    message.set_content(body)
    try:
        with smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=15) as smtp:
            smtp.starttls()
            if config.smtp_user:
                smtp.login(config.smtp_user, password)
            smtp.send_message(message)
        return True, "sent"
    except (smtplib.SMTPException, OSError) as exc:
        return False, str(exc)


def send_alert(
    config: DriftConfig,
    report: dict[str, Any],
    report_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    alerts = config.alerts
    title = alert_title(report)
    text = alert_text(report, report_paths)
    channel = alerts.channel

    if channel == "none":
        return {"sent": False, "reason": "no alert channel configured"}
    if channel in ("slack", "discord", "webhook"):
        url = alerts.webhook_url
        if not url:
            return {"sent": False, "reason": f"{channel} channel has no webhook_url"}
        if channel == "slack":
            payload = {"text": text}
        elif channel == "discord":
            payload = {"content": text[:1900]}
        else:
            payload = {
                "title": title,
                "text": text,
                "decision": report.get("verdict", {}).get("decision"),
                "score": report.get("verdict", {}).get("overall_score"),
                "dataset": report.get("dataset", {}).get("name"),
                "report_paths": report_paths or {},
            }
        ok, detail = _post_json(url, payload)
        return {"sent": ok, "channel": channel, "detail": detail}
    if channel == "ntfy":
        url = alerts.ntfy_topic_url
        if not url:
            return {"sent": False, "reason": "ntfy channel has no ntfy_topic_url"}
        request = urllib.request.Request(
            url,
            data=text.encode("utf-8"),
            headers={"Title": title.encode("ascii", "replace").decode("ascii"), "Priority": "high"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                ok = 200 <= response.status < 300
                return {"sent": ok, "channel": "ntfy", "detail": f"HTTP {response.status}"}
        except (urllib.error.URLError, OSError) as exc:
            return {"sent": False, "channel": "ntfy", "detail": str(exc)}
    if channel == "email":
        ok, detail = _send_email(alerts, title, text)
        return {"sent": ok, "channel": "email", "detail": detail}
    return {"sent": False, "reason": f"unsupported channel {channel}"}


def maybe_send_alert(
    config: DriftConfig,
    report: dict[str, Any],
    report_paths: dict[str, str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Send when severity and dry-run settings allow it."""
    alerts = config.alerts
    severity = str(report.get("verdict", {}).get("severity", "low"))
    minimum = SEVERITY_RANK.get(alerts.min_severity, 3)
    if SEVERITY_RANK.get(severity, 0) < minimum:
        return {
            "sent": False,
            "reason": f"severity '{severity}' is below alert threshold '{alerts.min_severity}'",
        }
    if alerts.dry_run and not force:
        return {
            "sent": False,
            "dry_run": True,
            "reason": "alerts.dry_run is true (pass --send-alerts to deliver)",
            "preview": alert_text(report, report_paths),
        }
    return send_alert(config, report, report_paths)
