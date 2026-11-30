"""Synthetic demo: a realistic support-churn incident in under a minute."""

from __future__ import annotations

import csv
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from drift_alert.config import DriftConfig, load_config
from drift_alert.data import Table, load_table
from drift_alert.encoding import FeatureEncoder
from drift_alert.models import SimpleModel, fit_logistic, sigmoid
from drift_alert.pipeline import ReportBundle, run_report

COLUMNS = [
    "event_ts",
    "tenure_months",
    "monthly_spend",
    "lifetime_value",
    "days_since_login",
    "support_tickets",
    "satisfaction",
    "plan",
    "country",
    "device",
    "signup_channel",
    "marketing_opt_in",
    "promo_flag",
    "message_text",
    "churned",
]

MONITORED_ONLY = {"lifetime_value", "promo_flag"}

_MESSAGES = {
    "general": [
        "How do I add a team member to my workspace",
        "Can you explain the difference between the pro and enterprise plan",
        "I need to update the billing contact on our account",
        "Where can I download last quarter invoices",
        "How do I change the workspace timezone",
    ],
    "technical": [
        "The app keeps crashing when I upload a large file",
        "Sync is stuck and nothing appears on the dashboard",
        "I cannot connect the API from our staging environment",
        "The mobile app logs me out every time I open it",
        "Exports time out after a few seconds on large reports",
    ],
    "billing": [
        "I was charged twice this month and need a refund for the duplicate",
        "Our invoice amount does not match the contract",
        "The card on file expired and I cannot update it",
        "We were billed for seats we removed last week",
    ],
    "cancel": [
        "I want to cancel my subscription and get a refund",
        "Please close our account at the end of the month",
        "We are switching vendors and need to cancel the renewal",
    ],
}
_SUFFIXES = ["Please advise urgently.", "Thanks in advance.", "This is blocking our team.", "Any update?"]

_PLAN_EFFECT = {"free": 0.45, "basic": 0.0, "pro": -0.35, "enterprise": -0.8, "trial_pass": 0.2}


def _format(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        return f"{float(value):.6g}"
    if isinstance(value, (int, np.integer, bool, np.bool_)):
        return str(int(value))
    return str(value)


def _write_csv(path: Path, columns: dict[str, np.ndarray], order: list[str]) -> None:
    n = len(columns[order[0]])
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(order)
        for i in range(n):
            writer.writerow([_format(columns[name][i]) for name in order])


def _make_rows(n: int, rng: np.random.Generator, drift: bool, start: float, end: float) -> dict[str, np.ndarray]:
    tenure = np.clip(rng.gamma(2.5, 8.0, n), 0.5, 240.0)
    base_spend = np.exp(rng.normal(3.9, 0.55, n))
    spend = base_spend * np.clip(rng.normal(1.28, 0.06, n), 0.8, 1.8) if drift else base_spend
    days_since_login = np.clip(rng.gamma(1.8, 6.0, n) + (3.0 if drift else 0.0), 0, 400)
    tickets = rng.poisson(1.05 if drift else 0.8, n).astype(float)
    satisfaction = np.clip(rng.normal(4.1, 0.7, n), 1.0, 5.0)
    # Lifetime value comes from the billing pipeline; in the incident it is
    # emitted in cents, i.e. exactly 100x its training scale.
    lifetime_value = base_spend * tenure * (0.6 + 0.8 * rng.random(n)) + 40
    if drift:
        lifetime_value = lifetime_value * 100.0

    if drift:
        plan = rng.choice(["free", "basic", "pro", "enterprise", "trial_pass"], n,
                          p=[0.38, 0.25, 0.18, 0.14, 0.05])
    else:
        plan = rng.choice(["free", "basic", "pro", "enterprise"], n, p=[0.45, 0.30, 0.18, 0.07])
    country = rng.choice(["US", "DE", "GB", "IN", "BR", "AU", "other"], n,
                         p=[0.40, 0.12, 0.10, 0.15, 0.08, 0.05, 0.10])
    device = rng.choice(["mobile", "desktop", "tablet"], n, p=[0.55, 0.30, 0.15])
    channel = rng.choice(["organic", "paid_search", "referral", "partner"], n,
                         p=[0.40, 0.25, 0.20, 0.15])
    opt_in = rng.choice(["yes", "no"], n, p=[0.35, 0.65])

    intent_p = {"general": 0.32, "technical": 0.28, "billing": 0.24, "cancel": 0.16} if drift else {
        "general": 0.40, "technical": 0.35, "billing": 0.20, "cancel": 0.05,
    }
    intents = rng.choice(list(intent_p), n, p=list(intent_p.values()))
    messages = []
    for intent in intents:
        template = _MESSAGES[intent][rng.integers(len(_MESSAGES[intent]))]
        if rng.random() < (0.45 if drift else 0.30):
            template = template + " " + _SUFFIXES[rng.integers(len(_SUFFIXES))]
        messages.append(template)

    # Churn depends on spend, tenure, recency, tickets, satisfaction and plan.
    n_spend = (np.log(spend) - 3.9) / 0.55
    n_days = (days_since_login - 11.0) / 8.0
    n_tenure = (tenure - 20.0) / 15.0
    plan_effect = np.array([_PLAN_EFFECT[p] for p in plan])
    z = (
        -1.65
        + 1.35 * n_spend
        + 0.5 * n_days
        + 0.3 * tickets
        - 0.8 * n_tenure
        - 0.35 * (satisfaction - 4.1)
        + plan_effect
        + np.where(channel == "paid_search", 0.15, 0.0)
    )
    churn = (rng.random(n) < sigmoid(z)).astype(float)

    satisfaction = satisfaction.copy()
    null_rate = 0.08 if drift else 0.02
    satisfaction[rng.choice(n, max(1, int(n * null_rate)), replace=False)] = np.nan
    if drift:
        satisfaction[rng.choice(n, max(1, int(n * 0.003)), replace=False)] = 7.0

    timestamps = rng.uniform(start, end, n)
    return {
        "event_ts": np.array(
            [datetime.fromtimestamp(float(t), tz=timezone.utc).isoformat(timespec="seconds") for t in timestamps],
            dtype=object,
        ),
        "tenure_months": tenure,
        "monthly_spend": spend,
        "lifetime_value": lifetime_value,
        "days_since_login": days_since_login,
        "support_tickets": tickets,
        "satisfaction": satisfaction,
        "plan": plan,
        "country": country,
        "device": device,
        "signup_channel": channel,
        "marketing_opt_in": opt_in,
        "promo_flag": np.zeros(n, dtype=float),
        "message_text": np.array(messages, dtype=object),
        "churned": churn,
        "_ts": timestamps,
    }


def generate_demo_data(
    out_dir: str | Path,
    *,
    seed: int = 7,
    reference_rows: int = 30_000,
    live_rows: int = 12_000,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Write data/reference.csv and data/live.csv with a realistic incident."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    now = float(now_epoch if now_epoch is not None else time.time())

    reference = _make_rows(
        reference_rows,
        np.random.default_rng(seed),
        drift=False,
        start=now - 180 * 86400,
        end=now - 60 * 86400,
    )
    live = _make_rows(
        live_rows,
        np.random.default_rng(seed + 1),
        drift=True,
        start=now - 30 * 3600 - 15 * 86400,
        end=now - 30 * 3600,
    )

    # Delayed labels: only rows older than the 7-day delay have a churn label.
    label_cutoff = now - 7 * 86400
    live["churned"] = np.where(live["_ts"] <= label_cutoff, live["churned"], np.nan)

    # A small share of replayed rows (pipeline bug) to exercise the duplicate check.
    n_dup = max(1, int(live_rows * 0.012))
    dup_idx = np.random.default_rng(seed + 2).choice(live_rows, size=n_dup, replace=False)
    for name in COLUMNS:
        if name not in live:
            continue
        live[name] = np.concatenate([live[name], live[name][dup_idx]])
    live["_ts"] = np.concatenate([live["_ts"], live["_ts"][dup_idx]])

    ref_path = out / "reference.csv"
    live_path = out / "live.csv"
    _write_csv(ref_path, reference, COLUMNS)
    _write_csv(live_path, live, COLUMNS)

    return {
        "reference_path": str(ref_path),
        "live_path": str(live_path),
        "reference_rows": int(len(reference["churned"])),
        "live_rows": int(len(live["churned"])),
        "reference_churn_rate": float(np.mean(reference["churned"])),
        "labeled_live_rows": int(np.isfinite(live["churned"]).sum()),
        "now": now,
    }


def train_demo_model(reference: Table, config: DriftConfig) -> SimpleModel:
    """Fit the small churn classifier the baseline fingerprints."""
    from drift_alert.model_centric import extract_target

    model_features = [
        feature
        for feature in config.features
        if feature.kind in ("numeric", "categorical", "boolean")
        and feature.name not in MONITORED_ONLY
    ]
    encoder = FeatureEncoder.fit(reference, model_features)
    X = encoder.transform(reference)
    y = extract_target(reference, config)
    labeled = np.isfinite(y)
    coef, intercept = fit_logistic(X[labeled], y[labeled], l2=2.0, iters=40)
    return SimpleModel.build(
        encoder,
        coef,
        intercept,
        task=config.target.task,
        version=config.model.version or "demo-model",
        threshold=config.model.threshold,
    )


def run_demo(
    config_path: str = "configs/demo.yaml",
    out_dir: str = "reports",
    *,
    seed: int = 7,
    reference_rows: int = 30_000,
    live_rows: int = 12_000,
) -> tuple[ReportBundle, dict[str, Any]]:
    """Generate data, fit the demo model, build a baseline and render a report."""
    config = load_config(config_path)
    # Hour-truncated anchor: rerunning the demo within the hour regenerates the
    # same batch, so the baseline is reused instead of piling up versions.
    anchor = math.floor(time.time() / 3600.0) * 3600.0
    info = generate_demo_data(
        "data", seed=seed, reference_rows=reference_rows, live_rows=live_rows, now_epoch=anchor
    )
    kinds = {feature.name: feature.kind for feature in config.features if feature.kind}
    reference = load_table(config.reference, kinds=kinds)
    model = train_demo_model(reference, config)
    model.save(config.model.path or "data/model.json")

    from drift_alert.baseline import create_baseline

    baseline, created = create_baseline(
        config, reference, notes="demo baseline (synthetic churn data)"
    )
    bundle = run_report(config, out_dir=out_dir, now_epoch=anchor)
    info.update(
        {
            "baseline_version": baseline.version,
            "baseline_created": created,
            "model_version": model.version,
            "data_dir": "data",
        }
    )
    return bundle, info
