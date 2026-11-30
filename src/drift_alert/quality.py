"""Schema and data-quality gates.

These checks run *before* any statistics. A missing column, a unit change or a
stale feed makes drift numbers meaningless, so they are surfaced first and can
block the drift verdict.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from drift_alert.config import DriftConfig
from drift_alert.data import Table, duplicate_rate

_SCALE_FACTORS = (1000.0, 100.0, 10.0, 0.1, 0.01, 0.001)


def _check(
    check_id: str,
    title: str,
    status: str,
    detail: str,
    *,
    column: str | None = None,
    value: float | None = None,
) -> dict[str, Any]:
    return {
        "id": check_id,
        "title": title,
        "status": status,
        "column": column,
        "detail": detail,
        "value": value,
    }


def run_quality_checks(
    config: DriftConfig,
    baseline_manifest: dict[str, Any],
    live: Table,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Run all schema/quality checks and return checks + a 0-100 quality score."""
    thresholds = config.thresholds
    checks: list[dict[str, Any]] = []
    schema_cols = {c["name"]: c for c in baseline_manifest.get("schema", {}).get("columns", [])}
    # Only columns the model actually consumes can invalidate the drift verdict.
    model_inputs = set((baseline_manifest.get("model") or {}).get("importances") or {})
    if not model_inputs:
        model_inputs = set((baseline_manifest.get("encoder") or {}).get("column_index") or {})
    if not model_inputs:
        model_inputs = set(config.model_features())
    live_names = set(live.names)

    # ---- schema ------------------------------------------------------
    target_name = config.target.name
    missing = sorted(
        name for name in schema_cols
        if name not in live_names and name != target_name
    )
    if missing:
        checks.append(
            _check(
                "schema.missing_columns",
                "Missing columns",
                "critical",
                "Batch is missing columns that existed at training time: " + ", ".join(missing),
            )
        )
    else:
        checks.append(_check("schema.missing_columns", "Missing columns", "pass", "All training columns present."))

    new_columns = sorted(name for name in live_names if name not in schema_cols)
    if new_columns:
        checks.append(
            _check(
                "schema.new_columns",
                "New columns",
                "info",
                "Columns not seen at training time (ignored by the reference fingerprint): "
                + ", ".join(new_columns),
            )
        )

    for name, col in schema_cols.items():
        if name not in live_names or name == target_name or col["kind"] in ("id", "datetime"):
            continue
        failures = live.meta.get("coerce_failures", {}).get(name, 0.0)
        observed = col["kind"]
        if failures > 0.05 and col["kind"] == "numeric":
            observed = "non-numeric values"
        elif failures > 0.05 and col["kind"] == "datetime":
            observed = "unparseable timestamps"
        if observed != col["kind"]:
            status = "critical" if name in model_inputs else "warn"
            checks.append(
                _check(
                    "schema.type_change",
                    "Type change",
                    status,
                    f"'{name}' was {col['kind']} at training time but the live batch looks like "
                    f"{observed}.",
                    column=name,
                )
            )

    # ---- volume ------------------------------------------------------
    meta = baseline_manifest.get("meta", {})
    expected = None
    window_days = None
    if config.time_column and config.expected_rows_per_day and live.has(config.time_column):
        stamps = live.timestamps(config.time_column)
        finite = stamps[np.isfinite(stamps)]
        if finite.size:
            span_days = max(1.0, (float(np.max(finite)) - float(np.min(finite))) / 86400.0)
            window_days = span_days
            expected = config.expected_rows_per_day * span_days
    if expected and expected > 0:
        ratio = live.n_rows / expected
        if ratio < 0.10:
            status, detail = "critical", f"{live.n_rows} rows received, expected ~{expected:.0f} ({ratio:.0%})."
        elif ratio < 0.50:
            status, detail = "warn", f"{live.n_rows} rows received, expected ~{expected:.0f} ({ratio:.0%})."
        else:
            status, detail = "pass", f"{live.n_rows} rows received (expected ~{expected:.0f})."
        checks.append(
            _check("volume.row_count", "Row volume", status, detail, value=ratio)
        )
    else:
        ref_rows = meta.get("row_count", 0)
        ratio = live.n_rows / ref_rows if ref_rows else 1.0
        status = "warn" if ratio < 0.5 else "pass"
        checks.append(
            _check("volume.row_count", "Row volume", status,
                   f"{live.n_rows} live rows vs {ref_rows} reference rows.", value=ratio)
        )

    # ---- null-rate spikes -------------------------------------------
    for name, col in schema_cols.items():
        if name not in live_names or name == target_name or col["kind"] in ("id", "datetime"):
            continue
        ref_rate = float(col.get("missing_rate", 0.0))
        live_rate = float(np.mean(live.missing_mask(name)))
        delta = live_rate - ref_rate
        ratio = (live_rate + 1e-9) / (ref_rate + 1e-9)
        if delta >= max(thresholds.null_rate_delta, 0.5 * ref_rate) and ratio >= 1.5:
            status = "critical" if delta >= 0.10 else "warn"
            checks.append(
                _check(
                    "quality.null_rate_spike",
                    "Null-rate spike",
                    status,
                    f"'{name}' null rate rose from {ref_rate:.1%} to {live_rate:.1%} "
                    f"(+{delta:.1%}).",
                    column=name,
                    value=delta,
                )
            )

    # ---- duplicates / frozen feed -----------------------------------
    dup_rate = duplicate_rate(live)
    reference_dup_rate = float(meta.get("duplicate_rate", 0.0))
    if dup_rate > 0.20:
        status, detail = "critical", (
            f"{dup_rate:.1%} of live rows are exact duplicates - the feed may be replayed/frozen."
        )
    elif dup_rate > max(thresholds.duplicate_rate, reference_dup_rate * 3 + 0.002):
        status, detail = "warn", (
            f"{dup_rate:.1%} of live rows are exact duplicates (training data: {reference_dup_rate:.1%})."
        )
    else:
        status, detail = "pass", f"{dup_rate:.1%} duplicate rows (training data: {reference_dup_rate:.1%})."
    checks.append(
        _check("quality.duplicates", "Duplicate rows", status, detail, value=dup_rate)
    )

    if config.time_column and live.has(config.time_column):
        stamps = live.timestamps(config.time_column)
        finite = stamps[np.isfinite(stamps)]
        if finite.size:
            unique_ratio = np.unique(finite).size / finite.size
            if unique_ratio < 0.25:
                checks.append(
                    _check(
                        "quality.frozen_timestamps",
                        "Frozen timestamps",
                        "warn",
                        f"Only {unique_ratio:.1%} of '{config.time_column}' values are distinct; "
                        "the batch may be a replayed snapshot.",
                        column=config.time_column,
                    )
                )

    # ---- constants / out of range / scale ---------------------------
    for name in config.features:
        if name.name not in live_names:
            continue
        col = schema_cols.get(name.name, {})
        kind = col.get("kind")
        if kind == "numeric":
            values = live.numeric(name.name)
            finite = values[np.isfinite(values)]
            if finite.size and np.unique(finite).size <= 1:
                ref_nunique = col.get("summary", {}).get("n", 0)
                status = "info" if ref_nunique <= 1 else "warn"
                checks.append(
                    _check(
                        "quality.constant",
                        "Constant column",
                        status,
                        f"'{name.name}' has a single distinct value in the live batch.",
                        column=name.name,
                    )
                )
            if name.min is not None or name.max is not None:
                outside = np.zeros(finite.size, dtype=bool)
                if name.min is not None:
                    outside |= finite < name.min
                if name.max is not None:
                    outside |= finite > name.max
                rate = float(np.mean(outside)) if finite.size else 0.0
                if rate > thresholds.out_of_range_rate:
                    bounds = f"[{name.min if name.min is not None else '-inf'}, " \
                             f"{name.max if name.max is not None else 'inf'}]"
                    status = "critical" if rate > 0.05 else "warn"
                    checks.append(
                        _check(
                            "quality.out_of_range",
                            "Out-of-range values",
                            status,
                            f"{rate:.2%} of '{name.name}' falls outside the expected range {bounds}.",
                            column=name.name,
                            value=rate,
                        )
                    )
            feature_info = (baseline_manifest.get("features") or {}).get(name.name, {})
            scale = _detect_scale_change(feature_info, finite)
            if scale:
                checks.append(
                    _check(
                        "quality.scale_change",
                        "Unit/scale change",
                        "critical",
                        f"'{name.name}' median moved by a factor of {scale['factor']:.4g} "
                        f"({scale['ref_median']:.4g} -> {scale['live_median']:.4g}); this looks like a "
                        "unit change (e.g. dollars -> cents), not genuine behaviour.",
                        column=name.name,
                        value=scale["factor"],
                    )
                )
        elif kind in ("categorical", "text"):
            values = live.categorical(name.name)
            non_null = [v for v in values if v is not None]
            if non_null and len(set(non_null)) == 1:
                ref_unique = int((baseline_manifest.get("features", {}).get(name.name) or {}).get("n_unique", 99) or 99)
                checks.append(
                    _check(
                        "quality.constant",
                        "Constant column",
                        "info" if ref_unique <= 1 else "warn",
                        f"'{name.name}' has a single distinct value in the live batch.",
                        column=name.name,
                    )
                )

    # ---- freshness ---------------------------------------------------
    freshness_col = config.freshness.column or config.time_column
    max_age = config.freshness.max_age_hours
    if freshness_col and live.has(freshness_col):
        stamps = live.timestamps(freshness_col)
        finite = stamps[np.isfinite(stamps)]
        if finite.size == 0:
            checks.append(
                _check("quality.stale_feed", "Feed freshness", "critical",
                       f"'{freshness_col}' has no parseable timestamps.", column=freshness_col)
            )
        else:
            now = float(now_epoch if now_epoch is not None else __import__("time").time())
            age_hours = (now - float(np.max(finite))) / 3600.0
            limit = max_age if max_age is not None else config.cadence_hours * 2
            if age_hours > limit * 3:
                status = "critical"
            elif age_hours > limit:
                status = "warn"
            else:
                status = "pass"
            detail = (
                f"Newest event is {age_hours:.1f}h old (limit {limit:.1f}h, cadence "
                f"{config.cadence_hours:.0f}h)."
            )
            if status != "pass":
                detail += " The feed is delayed or partially frozen - drift verdicts for recent data may be wrong."
            checks.append(
                _check("quality.stale_feed", "Feed freshness", status, detail,
                       column=freshness_col, value=age_hours)
            )

    # ---- unseen categories (summary; details live in univariate) -----
    for feature in config.features:
        if feature.kind not in ("categorical", "boolean"):
            continue
        info = baseline_manifest.get("features", {}).get(feature.name)
        if not info or feature.name not in live_names:
            continue
        known = {c["value"] for c in info.get("categories", []) if c["value"] != "__other__"}
        values = live.categorical(feature.name)
        non_null = [v for v in values if v is not None]
        if not non_null:
            continue
        unseen = Counter(v for v in non_null if v not in known)
        rate = sum(unseen.values()) / len(non_null)
        if rate > thresholds.unseen_category_rate:
            examples = ", ".join(f"'{v}' ({c})" for v, c in unseen.most_common(3))
            checks.append(
                _check(
                    "quality.unseen_categories",
                    "New categories",
                    "warn" if rate > 0.02 else "info",
                    f"{rate:.1%} of '{feature.name}' values were never seen in training: {examples}.",
                    column=feature.name,
                    value=rate,
                )
            )

    statuses = [c["status"] for c in checks]
    if "critical" in statuses:
        score = 100.0
    elif "warn" in statuses:
        warns = statuses.count("warn")
        score = min(70.0, 40.0 + 5.0 * (warns - 1))
    else:
        score = 0.0

    blocking = [
        c for c in checks
        if c["status"] == "critical"
        and (c.get("column") in model_inputs or c["id"] in {"schema.missing_columns", "volume.row_count"})
    ]
    counts = Counter(c["status"] for c in checks)
    return {
        "checks": checks,
        "score": score,
        "blocking": blocking,
        "counts": {
            "critical": counts.get("critical", 0),
            "warn": counts.get("warn", 0),
            "info": counts.get("info", 0),
            "pass": counts.get("pass", 0),
        },
        "duplicate_rate": dup_rate,
    }


def _detect_scale_change(col: dict[str, Any], live_values: np.ndarray) -> dict[str, float] | None:
    """Detect a constant multiplicative unit change (e.g. dollars -> cents)."""
    summary = col.get("summary") or {}
    ref_median = float(summary.get("median", np.nan))
    ref_min = float(summary.get("min", np.nan))
    ref_max = float(summary.get("max", np.nan))
    if not np.isfinite(ref_median) or ref_median == 0 or live_values.size < 20:
        return None
    live_median = float(np.median(live_values))
    if not np.isfinite(live_median) or live_median == 0:
        return None
    ratio = live_median / ref_median
    if ratio <= 0:
        return None
    # Compare the *rescaled* live values with the reference's central band. A
    # heavy tail means few live values exceed the reference maximum even when
    # every value has been multiplied by 100, so an "outside range" test alone
    # misses real unit bugs.
    low = summary.get("p10", ref_min)
    high = summary.get("p90", ref_max)
    if low is None or high is None:
        return None
    low, high = float(low), float(high)
    if not (np.isfinite(low) and np.isfinite(high)) or high <= low:
        return None
    for factor in _SCALE_FACTORS:
        # 20% tolerance: a real unit change is exact, but the underlying values
        # may also have drifted, so the observed ratio is rarely exactly 100.
        if abs(ratio / factor - 1.0) > 0.20:
            continue
        scaled = live_values / factor
        inside = float(np.mean((scaled >= low) & (scaled <= high)))
        outside_raw = float(np.mean((live_values < low) | (live_values > high)))
        if inside >= 0.5 and outside_raw >= 0.8:
            return {
                "factor": float(factor),
                "ref_median": ref_median,
                "live_median": live_median,
                "share_in_reference_band": inside,
                "share_outside_training_band": outside_raw,
            }
    return None

