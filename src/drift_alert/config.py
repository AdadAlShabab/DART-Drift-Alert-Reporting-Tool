"""Typed configuration for drift reports.

Configuration is YAML so that it lives next to CI jobs and cron definitions.
Every field has a production-safe default, and unknown keys are reported as
warnings rather than silently ignored (a typo in ``thresholds`` should not
quietly disable an alert).
"""

from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_KINDS = {"numeric", "categorical", "text", "datetime", "id", "boolean"}
VALID_TASKS = {"classification", "regression", "none"}
VALID_CHANNELS = {"slack", "discord", "webhook", "ntfy", "email", "none"}
VALID_SOURCES = {"csv", "parquet", "postgres", "s3", "jsonl"}

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """Raised when the configuration cannot be used as written."""


def _expand_env(value: Any) -> Any:
    """Expand ``${VAR}`` / ``${VAR:-default}`` in strings, recursively."""
    if isinstance(value, str):

        def repl(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            return default if default is not None else ""

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _check_keys(cls: type, data: dict[str, Any], warnings: list[str], path: str) -> None:
    known = {f.name for f in dataclasses.fields(cls)}
    for key in data:
        if key not in known:
            warnings.append(f"unknown config key '{path}.{key}' ignored")


def _as_float(value: Any, path: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path} must be a number, got {value!r}") from exc


def _as_int(value: Any, path: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path} must be an integer, got {value!r}") from exc


@dataclass
class SourceConfig:
    """Where the batch under test comes from."""

    type: str = "csv"
    path: str | None = None
    query: str | None = None
    url: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], warnings: list[str], path: str) -> "SourceConfig":
        data = data or {}
        _check_keys(cls, data, warnings, path)
        source = cls(
            type=str(data.get("type", "csv")).lower(),
            path=data.get("path"),
            query=data.get("query"),
            url=data.get("url"),
            options=dict(data.get("options", {})),
        )
        if source.type not in VALID_SOURCES:
            raise ConfigError(
                f"{path}.type must be one of {sorted(VALID_SOURCES)}, got {source.type!r}"
            )
        return source


@dataclass
class FeatureSpec:
    """Declared expectation for one column."""

    name: str
    kind: str | None = None
    min: float | None = None
    max: float | None = None
    unit: str | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        if self.kind is not None and self.kind not in VALID_KINDS:
            raise ConfigError(
                f"feature '{self.name}': kind must be one of {sorted(VALID_KINDS)}, "
                f"got {self.kind!r}"
            )

    @classmethod
    def from_dict(cls, data: Any, warnings: list[str], path: str) -> "FeatureSpec":
        if isinstance(data, str):
            return cls(name=data)
        if not isinstance(data, dict) or "name" not in data:
            raise ConfigError(f"{path} must be a string or mapping with a 'name'")
        _check_keys(cls, data, warnings, path)
        return cls(
            name=str(data["name"]),
            kind=data.get("kind"),
            min=None if data.get("min") is None else _as_float(data["min"], f"{path}.min"),
            max=None if data.get("max") is None else _as_float(data["max"], f"{path}.max"),
            unit=data.get("unit"),
            description=data.get("description"),
        )


@dataclass
class TargetConfig:
    name: str | None = None
    task: str = "classification"
    positive_label: Any = 1
    delay_days: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, warnings: list[str], path: str) -> "TargetConfig":
        data = data or {}
        _check_keys(cls, data, warnings, path)
        task = str(data.get("task", "classification")).lower()
        if task not in VALID_TASKS:
            raise ConfigError(f"{path}.task must be one of {sorted(VALID_TASKS)}, got {task!r}")
        delay_days = data.get("delay_days", 0) or 0
        if _as_int(delay_days, f"{path}.delay_days") < 0:
            raise ConfigError(f"{path}.delay_days must be >= 0")
        return cls(
            name=data.get("name"),
            task=task,
            positive_label=data.get("positive_label", 1),
            delay_days=_as_int(delay_days, f"{path}.delay_days"),
        )


@dataclass
class ModelConfig:
    path: str | None = None
    version: str | None = None
    task: str = "classification"
    threshold: float = 0.5

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, warnings: list[str], path: str) -> "ModelConfig":
        data = data or {}
        _check_keys(cls, data, warnings, path)
        task = str(data.get("task", "classification")).lower()
        if task not in VALID_TASKS:
            raise ConfigError(f"{path}.task must be one of {sorted(VALID_TASKS)}, got {task!r}")
        return cls(
            path=data.get("path"),
            version=data.get("version"),
            task=task,
            threshold=_as_float(data.get("threshold", 0.5), f"{path}.threshold"),
        )


@dataclass
class FreshnessConfig:
    column: str | None = None
    max_age_hours: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, warnings: list[str], path: str) -> "FreshnessConfig":
        data = data or {}
        _check_keys(cls, data, warnings, path)
        age = data.get("max_age_hours")
        return cls(
            column=data.get("column"),
            max_age_hours=None if age is None else _as_float(age, f"{path}.max_age_hours"),
        )


@dataclass
class Thresholds:
    """Decision thresholds. Defaults are documented in docs/METHODOLOGY.md."""

    fdr: float = 0.05
    min_n: int = 30
    psi_moderate: float = 0.10
    psi_major: float = 0.25
    material_score: float = 20.0
    overall_retrain: float = 65.0
    overall_investigate: float = 35.0
    domain_auc_notable: float = 0.60
    domain_auc_strong: float = 0.75
    perf_drop_significant: float = 0.02
    null_rate_delta: float = 0.02
    duplicate_rate: float = 0.01
    unseen_category_rate: float = 0.005
    out_of_range_rate: float = 0.001

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, warnings: list[str], path: str) -> "Thresholds":
        data = data or {}
        _check_keys(cls, data, warnings, path)
        values: dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            if f.name in data:
                raw = data[f.name]
                values[f.name] = (
                    _as_int(raw, f"{path}.{f.name}")
                    if f.name == "min_n"
                    else _as_float(raw, f"{path}.{f.name}")
                )
        thresholds = cls(**values)
        if not 0 < thresholds.fdr < 1:
            raise ConfigError(f"{path}.fdr must be in (0, 1)")
        if thresholds.min_n < 2:
            raise ConfigError(f"{path}.min_n must be >= 2")
        if not thresholds.overall_retrain > thresholds.overall_investigate:
            raise ConfigError(f"{path}: overall_retrain must exceed overall_investigate")
        return thresholds


@dataclass
class AlertConfig:
    channel: str = "none"
    webhook_url: str | None = None
    ntfy_topic_url: str | None = None
    min_severity: str = "high"
    dry_run: bool = True
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password_env: str = "SMTP_PASSWORD"
    email_from: str | None = None
    email_to: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, warnings: list[str], path: str) -> "AlertConfig":
        data = data or {}
        _check_keys(cls, data, warnings, path)
        channel = str(data.get("channel", "none")).lower()
        if channel not in VALID_CHANNELS:
            raise ConfigError(
                f"{path}.channel must be one of {sorted(VALID_CHANNELS)}, got {channel!r}"
            )
        to = data.get("email_to") or []
        if isinstance(to, str):
            to = [to]
        return cls(
            channel=channel,
            webhook_url=data.get("webhook_url") or None,
            ntfy_topic_url=data.get("ntfy_topic_url") or None,
            min_severity=str(data.get("min_severity", "high")).lower(),
            dry_run=bool(data.get("dry_run", True)),
            smtp_host=data.get("smtp_host"),
            smtp_port=_as_int(data.get("smtp_port", 587), f"{path}.smtp_port"),
            smtp_user=data.get("smtp_user"),
            smtp_password_env=data.get("smtp_password_env", "SMTP_PASSWORD"),
            email_from=data.get("email_from"),
            email_to=list(to),
        )


@dataclass
class ReportConfig:
    out_dir: str = "reports"
    title: str = "DART — Drift Alert Reporting Tool"
    formats: list[str] = field(default_factory=lambda: ["html", "md", "json"])
    history_buckets: int = 14

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, warnings: list[str], path: str) -> "ReportConfig":
        data = data or {}
        _check_keys(cls, data, warnings, path)
        formats = data.get("formats", ["html", "md", "json"])
        if isinstance(formats, str):
            formats = [formats]
        formats = [str(f).lower() for f in formats]
        bad = set(formats) - {"html", "md", "json"}
        if bad:
            raise ConfigError(f"{path}.formats contains unsupported values: {sorted(bad)}")
        return cls(
            out_dir=str(data.get("out_dir", "reports")),
            title=str(data.get("title", "DART — Drift Alert Reporting Tool")),
            formats=formats,
            history_buckets=_as_int(data.get("history_buckets", 14), f"{path}.history_buckets"),
        )


@dataclass
class SamplingConfig:
    max_rows: int = 200_000
    seed: int = 42
    reference_sample_rows: int = 10_000

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, warnings: list[str], path: str) -> "SamplingConfig":
        data = data or {}
        _check_keys(cls, data, warnings, path)
        sampling = cls(
            max_rows=_as_int(data.get("max_rows", 200_000), f"{path}.max_rows"),
            seed=_as_int(data.get("seed", 42), f"{path}.seed"),
            reference_sample_rows=_as_int(
                data.get("reference_sample_rows", 10_000), f"{path}.reference_sample_rows"
            ),
        )
        if sampling.max_rows < 100:
            raise ConfigError(f"{path}.max_rows must be >= 100")
        if sampling.reference_sample_rows < 0:
            raise ConfigError(f"{path}.reference_sample_rows must be >= 0")
        return sampling


@dataclass
class DriftConfig:
    name: str = "default"
    description: str = ""
    source: SourceConfig = field(default_factory=SourceConfig)
    reference: SourceConfig = field(default_factory=SourceConfig)
    time_column: str | None = None
    cadence_hours: float = 24.0
    expected_rows_per_day: int | None = None
    features: list[FeatureSpec] = field(default_factory=list)
    target: TargetConfig = field(default_factory=TargetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    freshness: FreshnessConfig = field(default_factory=FreshnessConfig)
    thresholds: Thresholds = field(default_factory=Thresholds)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    baseline_dir: str = "baselines"
    path: str | None = None
    warnings: list[str] = field(default_factory=list, repr=False)

    # ---- convenience -----------------------------------------------------
    def model_features(self) -> list[str]:
        """Features the model consumes (all declared features minus id-like)."""
        return [f.name for f in self.features if f.kind != "id"]

    # ---- loading ---------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict[str, Any], *, path: str | None = None) -> "DriftConfig":
        data = _expand_env(data or {})
        if not isinstance(data, dict):
            raise ConfigError("config root must be a mapping")
        warnings: list[str] = []
        known = {f.name for f in dataclasses.fields(cls)} - {"path", "warnings"}
        for key in data:
            if key not in known:
                warnings.append(f"unknown top-level config key '{key}' ignored")

        features_raw = data.get("features") or []
        if not isinstance(features_raw, list):
            raise ConfigError("features must be a list")
        features = [
            FeatureSpec.from_dict(item, warnings, f"features[{i}]")
            for i, item in enumerate(features_raw)
        ]
        if not features:
            raise ConfigError("features must declare at least one column")
        names = [f.name for f in features]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ConfigError(f"duplicate feature names: {sorted(dupes)}")

        cadence = _as_float(data.get("cadence_hours", 24.0), "cadence_hours")
        if cadence <= 0:
            raise ConfigError("cadence_hours must be > 0")
        expected = data.get("expected_rows_per_day")
        if expected is not None:
            expected = _as_int(expected, "expected_rows_per_day")
            if expected < 0:
                raise ConfigError("expected_rows_per_day must be >= 0")

        cfg = cls(
            name=str(data.get("name", "default")),
            description=str(data.get("description", "")),
            source=SourceConfig.from_dict(data.get("source") or {}, warnings, "source"),
            reference=SourceConfig.from_dict(data.get("reference") or {}, warnings, "reference"),
            time_column=data.get("time_column"),
            cadence_hours=cadence,
            expected_rows_per_day=expected,
            features=features,
            target=TargetConfig.from_dict(data.get("target"), warnings, "target"),
            model=ModelConfig.from_dict(data.get("model"), warnings, "model"),
            freshness=FreshnessConfig.from_dict(data.get("freshness"), warnings, "freshness"),
            thresholds=Thresholds.from_dict(data.get("thresholds"), warnings, "thresholds"),
            alerts=AlertConfig.from_dict(data.get("alerts"), warnings, "alerts"),
            report=ReportConfig.from_dict(data.get("report"), warnings, "report"),
            sampling=SamplingConfig.from_dict(data.get("sampling"), warnings, "sampling"),
            baseline_dir=str(data.get("baseline_dir", "baselines")),
            path=path,
            warnings=warnings,
        )
        if cfg.time_column is None and cfg.freshness.column:
            cfg.time_column = cfg.freshness.column
        return cfg

def load_config(path: str | Path) -> DriftConfig:
    """Load and validate a YAML configuration file."""
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"config file not found: {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:  # pragma: no cover - passthrough
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    return DriftConfig.from_dict(raw, path=str(config_path))
