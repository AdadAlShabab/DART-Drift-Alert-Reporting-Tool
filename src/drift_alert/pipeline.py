"""Report orchestration: baseline -> quality gates -> statistics -> verdict."""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from drift_alert import __version__
from drift_alert.baseline import Baseline, to_jsonable
from drift_alert.config import DriftConfig
from drift_alert.data import (
    DataError,
    Table,
    format_ts,
    load_table,
    sample_table,
)
from drift_alert.model_centric import analyse_model
from drift_alert.models import ModelError, SimpleModel
from drift_alert.multivariate import analyse_multivariate
from drift_alert.quality import run_quality_checks
from drift_alert.reporting.console_report import render_console
from drift_alert.reporting.html_report import render_html
from drift_alert.reporting.markdown_report import render_markdown
from drift_alert.scoring import build_verdict
from drift_alert.stats import histogram_counts, psi
from drift_alert.univariate import analyse_features


@dataclass
class ReportBundle:
    report: dict[str, Any]
    paths: dict[str, str]
    console_text: str


def _merge_labels(live: Table, labels_path: str, config: DriftConfig) -> Table:
    """Attach delayed labels by row order; explicit validation instead of guessing."""
    if not config.target.name:
        raise DataError("--labels requires target.name in the config")
    labels = load_table(
        dataclasses.replace(config.source, type="csv", path=labels_path),
        kinds={},  # infer: labels may be 0/1, true/false or yes/no
        max_rows=None,
    )
    if labels.n_rows != live.n_rows:
        raise DataError(
            f"labels file has {labels.n_rows:,} rows but the batch has {live.n_rows:,}; "
            "provide a labels file aligned row-for-row with the batch"
        )
    if not labels.has(config.target.name):
        raise DataError(f"labels file has no '{config.target.name}' column")
    merged = live.with_column(
        config.target.name,
        labels.columns[config.target.name],
        labels.kinds[config.target.name],
    )
    merged.meta["labels_source"] = labels_path
    return merged


def _build_timeline(
    config: DriftConfig,
    baseline: Baseline,
    live: Table,
    probs: np.ndarray | None,
    univariate: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per-bucket prediction PSI (+ top numeric feature PSI) to show when drift began."""
    if not config.time_column or not live.has(config.time_column):
        return []
    stamps = live.timestamps(config.time_column)
    finite = np.isfinite(stamps)
    if finite.sum() < 50:
        return []
    period = 86400.0 if config.cadence_hours <= 48 else config.cadence_hours * 3600.0
    buckets = np.floor(stamps / period)
    unique = sorted(int(b) for b in np.unique(buckets[finite]))
    if len(unique) < 2:
        return []
    unique = unique[-config.report.history_buckets :]

    pred_info = (baseline.manifest.get("predictions") or {}).get("psi") or {}
    pred_edges = np.asarray(pred_info.get("edges", []), dtype=float)
    pred_counts = np.asarray(pred_info.get("counts", []), dtype=float)
    can_pred = probs is not None and pred_edges.size >= 2 and pred_counts.sum() > 0

    top_numeric = next(
        (f for f in sorted(univariate["features"], key=lambda f: -f["score"]) if f["kind"] == "numeric"),
        None,
    )
    feat_edges = feat_counts = None
    if top_numeric and top_numeric.get("hist"):
        feat_edges = np.asarray(top_numeric["hist"]["edges"], dtype=float)
        feat_counts = np.asarray(top_numeric["hist"]["ref_counts"], dtype=float)

    timeline = []
    for bucket in unique:
        mask = (buckets == bucket) & finite
        rows = int(mask.sum())
        if rows == 0:
            continue
        entry: dict[str, Any] = {
            "bucket": bucket,
            "label": datetime.fromtimestamp(bucket * period, tz=timezone.utc).strftime("%b %d"),
            "start": format_ts(bucket * period),
            "rows": rows,
            "prediction_psi": None,
            "feature": None,
            "feature_psi": None,
            "mean_prediction": None,
        }
        if can_pred:
            counts = histogram_counts(probs[mask], pred_edges)
            entry["prediction_psi"] = float(
                psi(pred_counts / pred_counts.sum(), counts / counts.sum())
            )
            entry["mean_prediction"] = float(np.mean(probs[mask]))
        if feat_edges is not None and feat_counts is not None and top_numeric is not None:
            values = live.numeric(top_numeric["feature"])[mask]
            if np.isfinite(values).sum() > 20:
                counts = histogram_counts(values, feat_edges)
                entry["feature"] = top_numeric["feature"]
                entry["feature_psi"] = float(psi(feat_counts / feat_counts.sum(), counts / counts.sum()))
        timeline.append(entry)
    return timeline


def build_report(
    config: DriftConfig,
    baseline: Baseline,
    live: Table,
    probs: np.ndarray | None,
    *,
    source_label: str,
    now_epoch: float,
    runtime_warnings: list[str] | None = None,
    duration_seconds: float = 0.0,
    source_rows: int | None = None,
) -> dict[str, Any]:
    quality = run_quality_checks(config, baseline.manifest, live, now_epoch=now_epoch)
    univariate = analyse_features(config, baseline, live, config.thresholds)
    multivariate = analyse_multivariate(
        baseline, live, config.thresholds, seed=config.sampling.seed
    )
    model = analyse_model(config, baseline, live, probs, config.thresholds)
    verdict = build_verdict(config, univariate, multivariate, model, quality, config.thresholds)
    timeline = _build_timeline(config, baseline, live, probs, univariate)

    window = None
    if config.time_column and live.has(config.time_column):
        stamps = live.timestamps(config.time_column)
        finite = stamps[np.isfinite(stamps)]
        if finite.size:
            window = {
                "start": format_ts(float(np.min(finite))),
                "end": format_ts(float(np.max(finite))),
                "days": round((float(np.max(finite)) - float(np.min(finite))) / 86400.0, 1),
            }

    warnings = list(config.warnings) + list(runtime_warnings or [])
    report = {
        "format": "drift-report/1",
        "tool_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": {
            "config_path": config.path,
            "source": source_label,
            "live_rows": live.n_rows,
            "source_rows": int(source_rows if source_rows is not None else live.n_rows),
            "analyzed_rows": live.n_rows,
            "sampled": bool(source_rows is not None and source_rows > live.n_rows),
            "seed": config.sampling.seed,
            "duration_seconds": round(duration_seconds, 2),
            "window": window,
            "now": format_ts(now_epoch),
        },
        "dataset": {
            "name": config.name,
            "description": config.description,
            "cadence_hours": config.cadence_hours,
            "time_column": config.time_column,
            "features": [
                {
                    "name": f.name,
                    "kind": f.kind,
                    "unit": f.unit,
                    "min": f.min,
                    "max": f.max,
                }
                for f in config.features
            ],
            "target": dataclasses.asdict(config.target),
            "model": {
                "path": config.model.path,
                "version": config.model.version,
                "task": config.model.task,
                "threshold": config.model.threshold,
            },
        },
        "baseline": {
            "version": baseline.version,
            "created_at": baseline.manifest.get("meta", {}).get("created_at"),
            "row_count": baseline.manifest.get("meta", {}).get("row_count"),
            "data_hash": baseline.manifest.get("meta", {}).get("data_hash"),
            "model_version": baseline.manifest.get("meta", {}).get("model_version"),
            "artifact_sha256": baseline.manifest.get("meta", {}).get("artifact_sha256"),
            "reference_source": baseline.manifest.get("meta", {}).get("reference_source"),
            "path": str(baseline.path) if baseline.path else None,
        },
        "quality": quality,
        "univariate": univariate,
        "multivariate": multivariate,
        "model_centric": model,
        "verdict": verdict,
        "timeline": timeline,
        "thresholds": dataclasses.asdict(config.thresholds),
        "warnings": warnings,
    }
    return report


def run_report(
    config: DriftConfig,
    *,
    live_path: str | None = None,
    labels_path: str | None = None,
    baseline_version: int | None = None,
    out_dir: str | None = None,
    send_alerts: bool = False,
    now_epoch: float | None = None,
) -> ReportBundle:
    """Load data, run every stage and write HTML/Markdown/JSON reports."""
    from drift_alert.baseline import load_latest_baseline

    started = time.perf_counter()
    now = float(now_epoch if now_epoch is not None else time.time())
    runtime_warnings: list[str] = []
    baseline = load_latest_baseline(config, baseline_version)

    source = dataclasses.replace(config.source, path=live_path) if live_path else config.source
    kinds = {
        column["name"]: column["kind"]
        for column in baseline.manifest.get("schema", {}).get("columns", [])
    }
    live = load_table(source, kinds=kinds, max_rows=None, seed=config.sampling.seed)
    if live.n_rows == 0:
        raise DataError("the live batch contains no rows")
    if labels_path:
        live = _merge_labels(live, labels_path, config)
    source_rows = live.n_rows

    if live.n_rows > config.sampling.max_rows:
        runtime_warnings.append(
            f"Analyzed a deterministic {config.sampling.max_rows:,}-row sample of "
            f"{live.n_rows:,} live rows (sampling.max_rows). P-values scale with the sample, "
            "not the population."
        )
        live = sample_table(live, config.sampling.max_rows, seed=config.sampling.seed)

    model: SimpleModel | None = None
    if config.model.path:
        try:
            model = SimpleModel.load(config.model.path)
        except ModelError as exc:
            runtime_warnings.append(f"Model could not be loaded: {exc}")
    probs = None
    if model is not None:
        try:
            probs = model.predict(live)
        except Exception as exc:  # pragma: no cover - defensive
            runtime_warnings.append(f"Model could not score the live batch: {exc}")

    report = build_report(
        config,
        baseline,
        live,
        probs,
        source_label=str(getattr(source, "path", None) or source.type),
        now_epoch=now,
        runtime_warnings=runtime_warnings,
        duration_seconds=time.perf_counter() - started,
        source_rows=source_rows,
    )

    out_path = Path(out_dir or config.report.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    formats = config.report.formats
    if "html" in formats:
        html_path = out_path / "drift_report.html"
        html_path.write_text(render_html(report), encoding="utf-8")
        paths["html"] = str(html_path)
    if "md" in formats:
        md_path = out_path / "drift_report.md"
        md_path.write_text(render_markdown(report), encoding="utf-8")
        paths["md"] = str(md_path)
    if "json" in formats:
        import json

        json_path = out_path / "drift_report.json"
        json_path.write_text(
            json.dumps(to_jsonable(report), indent=2, allow_nan=False), encoding="utf-8"
        )
        paths["json"] = str(json_path)

    from drift_alert.alerts import maybe_send_alert

    try:
        alert_result = maybe_send_alert(config, report, report_paths=paths, force=send_alerts)
    except Exception as exc:  # pragma: no cover - alerts must never break a report
        alert_result = {"sent": False, "reason": f"alert error: {exc}"}
    report["alert"] = alert_result
    if "json" in formats:
        import json

        Path(paths["json"]).write_text(
            json.dumps(to_jsonable(report), indent=2, allow_nan=False), encoding="utf-8"
        )

    console_text = render_console(report, paths)
    return ReportBundle(report=report, paths=paths, console_text=console_text)
