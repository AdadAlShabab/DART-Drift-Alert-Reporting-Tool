"""Baseline ("training fingerprint") artifacts.

A baseline is a single portable ``.zip`` containing:

* ``manifest.json`` -- schema, per-feature summaries, correlations, model info
* ``arrays.npz``    -- quantile sketches, reference sample for the domain
  classifier, PCA components and the reference reconstruction-error sketch

The raw training table is not needed after creation. A de-identified sample of
at most ``sampling.reference_sample_rows`` encoded rows is retained so the
domain classifier can be fitted later; set it to 0 to disable that test.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from drift_alert import __version__
from drift_alert.config import DriftConfig
from drift_alert.data import Table, duplicate_rate
from drift_alert.encoding import FeatureEncoder
from drift_alert.models import SimpleModel
from drift_alert.stats import describe, histogram_counts, quantile_sketch
from drift_alert.text import (
    embed_texts,
    embedding_bootstrap_std,
    tokenize,
)

BASELINE_FORMAT = "drift-baseline/2"
EMBED_DIM = 128
TOP_CATEGORIES = 300
TOP_TOKENS = 500
SKETCH_POINTS = 2001


class BaselineError(RuntimeError):
    """Raised when a baseline cannot be built, saved or loaded."""


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays into JSON-safe Python objects."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_key(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name)


# ---------------------------------------------------------------------------
# Feature summaries
# ---------------------------------------------------------------------------


def _summarize_numeric(values: np.ndarray) -> dict[str, Any]:
    finite = values[np.isfinite(values)]
    summary = describe(finite)
    summary["missing_rate"] = float(np.mean(~np.isfinite(values))) if values.size else 1.0
    summary["n_obs"] = int(finite.size)
    return summary


def _numeric_arrays(values: np.ndarray) -> dict[str, np.ndarray]:
    finite = values[np.isfinite(values)]
    sketch = quantile_sketch(finite, SKETCH_POINTS)
    if finite.size >= 2:
        hist_edges = np.unique(np.quantile(finite, np.linspace(0, 1, 21)))
        psi_edges = np.unique(np.quantile(finite, np.linspace(0, 1, 11)))
    else:
        centre = float(finite[0]) if finite.size else 0.0
        hist_edges = np.array([centre - 0.5, centre + 0.5])
        psi_edges = np.array([centre - 0.5, centre + 0.5])
    if hist_edges.size < 2:
        hist_edges = np.array([float(hist_edges[0]), float(hist_edges[0]) + 1.0])
    if psi_edges.size < 2:
        psi_edges = hist_edges[:2].copy()
    return {
        "sketch": sketch,
        "hist": {"edges": hist_edges, "counts": histogram_counts(finite, hist_edges)},
        "psi": {"edges": psi_edges, "counts": histogram_counts(finite, psi_edges)},
    }


def _categorical_summary(values: np.ndarray) -> dict[str, Any]:
    counts: Counter[str] = Counter(str(v) for v in values if v is not None)
    total = sum(counts.values())
    ranked = counts.most_common(TOP_CATEGORIES)
    other = total - sum(c for _, c in ranked)
    categories = [{"value": value, "count": count} for value, count in ranked]
    if other > 0:
        categories.append({"value": "__other__", "count": other})
    rates = np.array([c / total for c in counts.values()]) if total else np.array([])
    entropy = float(-np.sum(rates[rates > 0] * np.log(rates[rates > 0]))) if rates.size else 0.0
    return {
        "n_obs": total,
        "missing_rate": float(np.mean(np.array([v is None for v in values]))) if len(values) else 1.0,
        "n_unique": int(len(counts)),
        "categories": categories,
        "truncated": len(counts) > TOP_CATEGORIES,
        "entropy": entropy,
    }


def _text_summary(texts: Sequence[str]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    lengths = np.array([len(t.split()) for t in texts], dtype=float)
    length_summary = describe(lengths)
    length_summary["missing_rate"] = float(np.mean([t == "" for t in texts])) if texts else 1.0
    length_summary["n_obs"] = int(lengths.size)
    length_arrays = _numeric_arrays(lengths)

    tokens: Counter[str] = Counter()
    total_tokens = 0
    for text in texts[:20_000]:
        doc_tokens = tokenize(text)
        tokens.update(doc_tokens)
        total_tokens += len(doc_tokens)
    top = tokens.most_common(TOP_TOKENS)
    top_total = sum(c for _, c in top)
    vocab_size = len(tokens)
    tail_rate = (total_tokens - top_total) / total_tokens if total_tokens else 0.0

    embeddings = embed_texts(list(texts[:5000]), EMBED_DIM)
    centroid = embeddings.mean(axis=0) if embeddings.size else np.zeros(EMBED_DIM)
    norm = np.linalg.norm(centroid)
    if norm > 0:
        centroid = centroid / norm
    spread = embedding_bootstrap_std(embeddings, centroid, seed=0)

    summary = {
        "n_obs": len(texts),
        "missing_rate": float(np.mean([t == "" for t in texts])) if texts else 1.0,
        "length": {
            "summary": length_summary,
            "hist": {
                "edges": length_arrays["hist"]["edges"].tolist(),
                "counts": length_arrays["hist"]["counts"].tolist(),
            },
            "psi": {
                "edges": length_arrays["psi"]["edges"].tolist(),
                "counts": length_arrays["psi"]["counts"].tolist(),
            },
        },
        "vocabulary": {
            "total_tokens": total_tokens,
            "vocab_size": vocab_size,
            "top": [{"value": token, "count": count} for token, count in top],
            "tail_rate": tail_rate,
            "mean_tokens": float(np.mean(lengths)) if lengths.size else 0.0,
            "ttr": len(tokens) / total_tokens if total_tokens else 0.0,
        },
        "embedding": {
            "dim": EMBED_DIM,
            "bootstrap_std": spread,
        },
    }
    arrays = {
        "length_sketch": length_arrays["sketch"],
        "embedding_centroid": centroid.astype(np.float32),
    }
    return summary, arrays


# ---------------------------------------------------------------------------
# Baseline object
# ---------------------------------------------------------------------------


class Baseline:
    """Loaded baseline artifact."""

    def __init__(
        self,
        manifest: dict[str, Any],
        arrays: dict[str, np.ndarray],
        path: Path | None = None,
    ) -> None:
        self.manifest = manifest
        self.arrays = arrays
        self.path = path
        self.version = int(manifest.get("meta", {}).get("version", 0))

    # -- lookups -------------------------------------------------------
    @property
    def features(self) -> dict[str, Any]:
        return self.manifest.get("features", {})

    def feature(self, name: str) -> dict[str, Any] | None:
        return self.features.get(name)

    def sketch(self, name: str) -> np.ndarray | None:
        key = f"sketch__{_safe_key(name)}"
        return self.arrays.get(key)

    def embedding(self, name: str) -> np.ndarray | None:
        return self.arrays.get(f"embedding_centroid__{_safe_key(name)}")

    # -- persistence ---------------------------------------------------
    def save(self, path: str | Path) -> Path:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **{k: v for k, v in self.arrays.items()})
        manifest_bytes = json.dumps(to_jsonable(self.manifest), indent=1, sort_keys=True).encode()
        with zipfile.ZipFile(file_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", manifest_bytes)
            zf.writestr("arrays.npz", buffer.getvalue())
        self.path = file_path
        return file_path

    @classmethod
    def load(cls, path: str | Path) -> "Baseline":
        file_path = Path(path)
        if not file_path.exists():
            raise BaselineError(f"baseline artifact not found: {file_path}")
        try:
            with zipfile.ZipFile(file_path) as zf:
                manifest = json.loads(zf.read("manifest.json"))
                with np.load(io.BytesIO(zf.read("arrays.npz"))) as data:
                    arrays = {key: data[key].copy() for key in data.files}
        except (KeyError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
            raise BaselineError(f"corrupt baseline artifact: {file_path}") from exc
        fmt = manifest.get("format")
        if fmt != BASELINE_FORMAT:
            raise BaselineError(
                f"unsupported baseline format {fmt!r}; rebuild with 'drift baseline create'"
            )
        return cls(manifest, arrays, file_path)


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def build_baseline(
    config: DriftConfig,
    reference: Table,
    *,
    version: int = 1,
    notes: str = "",
    model: SimpleModel | None = None,
) -> Baseline:
    """Compute the training fingerprint from a reference table."""
    manifest: dict[str, Any] = {
        "format": BASELINE_FORMAT,
        "tool_version": __version__,
        "created_at": _now_iso(),
        "meta": {
            "name": config.name,
            "version": version,
            "notes": notes,
            "row_count": reference.n_rows,
            "sampled_rows": reference.n_rows,
            "reference_source": reference.meta.get("source"),
            "data_hash": reference.hash()[:32],
            "model_version": model.version if model else None,
            "model_task": model.task if model else None,
            "duplicate_rate": duplicate_rate(reference),
            "created_at": _now_iso(),
            "tool_version": __version__,
        },
        "schema": {"columns": [], "n_rows": reference.n_rows},
        "features": {},
        "correlations": {},
        "pca": {},
        "model": {},
        "predictions": {},
        "target": {},
        "config": {
            "features": [
                {"name": f.name, "kind": f.kind, "min": f.min, "max": f.max, "unit": f.unit}
                for f in config.features
            ],
            "time_column": config.time_column,
            "cadence_hours": config.cadence_hours,
            "fdr": config.thresholds.fdr,
            "sampling": {
                "max_rows": config.sampling.max_rows,
                "seed": config.sampling.seed,
                "reference_sample_rows": config.sampling.reference_sample_rows,
            },
        },
    }
    arrays: dict[str, np.ndarray] = {}

    # ---- schema + per-feature summaries -----------------------------
    for name in reference.names:
        kind = reference.kinds.get(name, "categorical")
        missing_rate = float(np.mean(reference.missing_mask(name)))
        schema_entry = {"name": name, "kind": kind, "missing_rate": missing_rate}
        if kind == "numeric":
            values = reference.numeric(name)
            summary = _summarize_numeric(values)
            numeric_arrays = _numeric_arrays(values)
            arrays[f"sketch__{_safe_key(name)}"] = numeric_arrays["sketch"].astype(np.float64)
            manifest["features"][name] = {
                "kind": "numeric",
                "summary": summary,
                "hist": {
                    "edges": numeric_arrays["hist"]["edges"].tolist(),
                    "counts": numeric_arrays["hist"]["counts"].tolist(),
                },
                "psi": {
                    "edges": numeric_arrays["psi"]["edges"].tolist(),
                    "counts": numeric_arrays["psi"]["counts"].tolist(),
                },
            }
        elif kind in ("categorical", "boolean"):
            values = reference.categorical(name)
            manifest["features"][name] = {"kind": "categorical", **_categorical_summary(values)}
        elif kind == "text":
            summary, text_arrays = _text_summary(reference.text(name))
            for key, value in text_arrays.items():
                arrays[f"{key}__{_safe_key(name)}"] = value
            arrays[f"sketch__{_safe_key(name)}"] = text_arrays["length_sketch"]
            manifest["features"][name] = {"kind": "text", **summary}
        elif kind == "datetime":
            values = reference.timestamps(name)
            finite = values[np.isfinite(values)]
            manifest["features"][name] = {
                "kind": "datetime",
                "min": float(np.min(finite)) if finite.size else None,
                "max": float(np.max(finite)) if finite.size else None,
                "missing_rate": missing_rate,
            }
        else:  # id
            manifest["features"][name] = {"kind": "id", "missing_rate": missing_rate}
        manifest["schema"]["columns"].append(schema_entry)

    # ---- correlations (numeric, rank-based) -------------------------
    numeric_features = [f.name for f in config.features if reference.kinds.get(f.name) == "numeric"][:40]
    if len(numeric_features) >= 2:
        matrix, n_used = _correlation_matrix(reference, numeric_features)
        arrays["corr_matrix"] = matrix
        manifest["correlations"] = {
            "columns": numeric_features,
            "n": int(n_used),
            "method": "spearman",
            "matrix_key": "corr_matrix",
        }

    # ---- PCA reconstruction model -----------------------------------
    if len(numeric_features) >= 2:
        pca = _fit_pca(reference, numeric_features, arrays)
        manifest["pca"] = pca

    # ---- encoder + reference sample for domain classifier -----------
    model_features = [f for f in config.features if reference.kinds.get(f.name) in ("numeric", "categorical", "boolean")]
    if model_features:
        encoder = (model.encoder if model else None) or FeatureEncoder.fit(reference, model_features)
        manifest["encoder"] = encoder.spec
        limit = config.sampling.reference_sample_rows
        if limit and reference.n_rows > limit:
            sample = reference.sample(limit, seed=config.sampling.seed)
        else:
            sample = reference
        matrix = encoder.transform(sample)
        arrays["domain_matrix"] = matrix.astype(np.float32)
        manifest["encoder"]["reference_sample_rows"] = int(matrix.shape[0])

    # ---- model predictions, labels and calibration ------------------
    if config.target.name and reference.has(config.target.name):
        from drift_alert.model_centric import extract_target

        y = extract_target(reference, config)
        labeled = np.isfinite(y)
        manifest["target"] = {
            "name": config.target.name,
            "task": config.target.task or "classification",
            "n_labeled": int(labeled.sum()),
            "missing_rate": float(np.mean(~labeled)),
        }
        if config.target.task == "classification":
            rate = float(np.mean(y[labeled])) if labeled.any() else float("nan")
            manifest["target"]["positive_rate"] = rate
        else:
            manifest["target"].update(
                {k: v for k, v in describe(y[labeled]).items() if k != "n"}
            )

    if model is not None:
        predictions = model.predict(reference)
        pred_arrays = _numeric_arrays(predictions)
        arrays["pred_sketch"] = pred_arrays["sketch"]
        prediction_info: dict[str, Any] = {
            "kind": "probability" if model.task == "classification" else "value",
            "summary": _summarize_numeric(predictions),
            "hist": {
                "edges": pred_arrays["hist"]["edges"].tolist(),
                "counts": pred_arrays["hist"]["counts"].tolist(),
            },
            "psi": {
                "edges": pred_arrays["psi"]["edges"].tolist(),
                "counts": pred_arrays["psi"]["counts"].tolist(),
            },
            "threshold": model.threshold,
        }
        if model.task == "classification":
            prediction_info["rate"] = float(np.mean(predictions >= model.threshold))
        manifest["model"] = {
            "version": model.version,
            "task": model.task,
            "threshold": model.threshold,
            "importances": model.importances,
            "features": list(model.importances.keys()),
        }
        if manifest["target"].get("n_labeled"):
            from drift_alert.model_centric import classification_metrics, fit_calibration, regression_metrics

            y_labeled = y[labeled]
            p_labeled = predictions[labeled]
            if model.task == "classification":
                prediction_info["performance"] = classification_metrics(
                    y_labeled, p_labeled, model.threshold
                )
                prediction_info["calibration"] = fit_calibration(y_labeled, p_labeled)
            else:
                prediction_info["performance"] = regression_metrics(y_labeled, p_labeled)
                prediction_info["error_model"] = _fit_error_model(y_labeled, p_labeled)
        manifest["predictions"] = prediction_info
    elif manifest["target"]:
        manifest["model"] = {"version": config.model.version, "task": config.model.task, "importances": {}}

    return Baseline(manifest, arrays)


def _correlation_matrix(table: Table, columns: Sequence[str], max_n: int = 8000) -> tuple[np.ndarray, int]:
    from drift_alert.stats import spearman

    n = min(table.n_rows, max_n)
    subset = table.sample(n, seed=1) if table.n_rows > n else table
    matrix = np.eye(len(columns))
    for i, a in enumerate(columns):
        for j in range(i + 1, len(columns)):
            rho = spearman(subset.numeric(a), subset.numeric(columns[j]))
            matrix[i, j] = matrix[j, i] = rho if np.isfinite(rho) else 0.0
    return matrix, n


def _fit_pca(table: Table, columns: Sequence[str], arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    subset = table.sample(min(table.n_rows, 20_000), seed=2) if table.n_rows > 20_000 else table
    raw = np.column_stack([subset.numeric(c) for c in columns])
    with np.errstate(invalid="ignore"):
        means = np.nanmean(raw, axis=0)
        stds = np.nanstd(raw, axis=0, ddof=1)
    stds = np.where(np.isfinite(stds) & (stds > 0), stds, 1.0)
    means = np.where(np.isfinite(means), means, 0.0)
    X = (raw - means) / stds
    X = np.where(np.isfinite(X), X, 0.0)
    X = X - X.mean(axis=0, keepdims=True)
    if X.shape[0] < 5 or X.shape[1] < 2:
        return {}
    _, singular, vt = np.linalg.svd(X, full_matrices=False)
    variance = (singular**2) / max(X.shape[0] - 1, 1)
    total = float(variance.sum())
    if total <= 0:
        return {}
    cumulative = np.cumsum(variance) / total
    k = int(np.searchsorted(cumulative, 0.90) + 1)
    k = max(2, min(k, 20, vt.shape[0]))
    components = vt[:k]
    recon = X - (X @ components.T) @ components
    errors = np.sqrt(np.mean(recon**2, axis=1))
    sketch = quantile_sketch(errors, SKETCH_POINTS)
    arrays["pca_components"] = components.astype(np.float32)
    arrays["pca_recon_sketch"] = sketch
    return {
        "columns": list(columns),
        "mean": means.tolist(),
        "std": stds.tolist(),
        "n_components": k,
        "explained_variance": float(cumulative[k - 1]),
        "reference_error": describe(errors),
        "reference_sample_rows": int(X.shape[0]),
    }


def _fit_error_model(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Bin reference absolute errors by predicted value (DLE-style error model)."""
    finite = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[finite], pred[finite]
    if y.size < 50:
        return {}
    edges = np.unique(np.quantile(pred, np.linspace(0, 1, 11)))
    if edges.size < 2:
        return {}
    bin_idx = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, edges.size - 2)
    mae = np.zeros(edges.size - 1)
    rmse = np.zeros(edges.size - 1)
    share = np.zeros(edges.size - 1)
    for b in range(edges.size - 1):
        mask = bin_idx == b
        share[b] = mask.mean()
        if mask.any():
            err = pred[mask] - y[mask]
            mae[b] = float(np.mean(np.abs(err)))
            rmse[b] = float(np.sqrt(np.mean(err**2)))
    return {
        "edges": edges.tolist(),
        "mae": mae.tolist(),
        "rmse": rmse.tolist(),
        "share": share.tolist(),
        "n": int(y.size),
    }


# ---------------------------------------------------------------------------
# Version registry
# ---------------------------------------------------------------------------


def baseline_home(config: DriftConfig) -> Path:
    return Path(config.baseline_dir) / config.name


def _registry_path(config: DriftConfig) -> Path:
    return baseline_home(config) / "registry.json"


def load_registry(config: DriftConfig) -> dict[str, Any]:
    path = _registry_path(config)
    if not path.exists():
        return {"name": config.name, "latest": 0, "versions": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BaselineError(f"registry is corrupt: {path}") from exc


def _save_registry(config: DriftConfig, registry: dict[str, Any]) -> None:
    path = _registry_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(to_jsonable(registry), indent=2), encoding="utf-8")
    tmp.replace(path)


def _artifact_name(config: DriftConfig, version: int, data_hash: str) -> str:
    return f"baseline-v{version:03d}-{data_hash[:8]}.zip"


def _signature(config: DriftConfig, reference: Table, model: SimpleModel | None) -> str:
    payload = {
        "data_hash": reference.hash()[:32],
        "model_version": model.version if model else None,
        "features": [
            {"name": f.name, "kind": f.kind, "min": f.min, "max": f.max} for f in config.features
        ],
        "format": BASELINE_FORMAT,
        "tool_version": __version__,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def list_baselines(config: DriftConfig) -> dict[str, Any]:
    return load_registry(config)


def create_baseline(
    config: DriftConfig,
    reference: Table,
    *,
    notes: str = "",
    force: bool = False,
    reuse: bool = True,
) -> tuple[Baseline, bool]:
    """Create (or reuse) a baseline version. Returns (baseline, created)."""
    registry = load_registry(config)
    model = None
    if config.model.path:
        model_path = Path(config.model.path)
        if model_path.exists():
            model = SimpleModel.load(model_path)

    signature = _signature(config, reference, model)
    if reuse and not force and registry["versions"]:
        latest = registry["versions"][-1]
        if latest.get("signature") == signature:
            artifact = baseline_home(config) / latest["artifact"]
            if artifact.exists():
                return Baseline.load(artifact), False

    version = int(registry.get("latest", 0)) + 1
    baseline = build_baseline(config, reference, version=version, notes=notes, model=model)
    data_hash = baseline.manifest["meta"]["data_hash"]
    artifact_name = _artifact_name(config, version, data_hash)
    artifact_path = baseline_home(config) / artifact_name
    baseline.save(artifact_path)
    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    # Recorded in memory + registry only: an artifact cannot contain its own hash.
    baseline.manifest["meta"]["artifact_sha256"] = digest

    registry["latest"] = version
    registry["versions"].append(
        {
            "version": version,
            "artifact": artifact_name,
            "created_at": baseline.manifest["meta"]["created_at"],
            "rows": baseline.manifest["meta"]["row_count"],
            "data_hash": data_hash,
            "model_version": baseline.manifest["meta"].get("model_version"),
            "notes": notes,
            "signature": signature,
            "artifact_sha256": digest,
        }
    )
    _save_registry(config, registry)
    return baseline, True


def load_latest_baseline(config: DriftConfig, version: int | None = None) -> Baseline:
    registry = load_registry(config)
    if not registry["versions"]:
        raise BaselineError(
            f"no baseline for '{config.name}'; run 'drift baseline create --config <config>' first"
        )
    wanted = version if version is not None else int(registry["latest"])
    entry = next((v for v in registry["versions"] if v["version"] == wanted), None)
    if entry is None:
        available = ", ".join(str(v["version"]) for v in registry["versions"])
        raise BaselineError(f"baseline version {wanted} not found (available: {available})")
    baseline = Baseline.load(baseline_home(config) / entry["artifact"])
    baseline.manifest["meta"]["artifact_sha256"] = entry.get("artifact_sha256")
    return baseline


def prune_baselines(config: DriftConfig, keep: int = 5) -> list[str]:
    """Remove old artifacts, keeping the newest ``keep`` versions."""
    registry = load_registry(config)
    versions = registry["versions"]
    if len(versions) <= keep:
        return []
    removed: list[str] = []
    keep_versions = {v["version"] for v in versions[-keep:]}
    for entry in versions:
        if entry["version"] in keep_versions:
            continue
        path = baseline_home(config) / entry["artifact"]
        if path.exists():
            path.unlink()
            removed.append(entry["artifact"])
    registry["versions"] = [v for v in versions if v["version"] in keep_versions]
    _save_registry(config, registry)
    return removed
