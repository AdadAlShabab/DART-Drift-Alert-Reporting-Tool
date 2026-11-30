"""A small, portable linear model format + logistic fitter.

The demo ships a real fitted classifier, and production users can export any
linear/logistic model to this JSON format (or, more commonly, point the config
at the batch's prediction column and skip model loading entirely). Keeping the
format explicit means a baseline artifact is reproducible without the training
stack.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from drift_alert.data import Table
from drift_alert.encoding import FeatureEncoder


class ModelError(RuntimeError):
    """Raised when a model file cannot be loaded or applied."""


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


class SimpleModel:
    """Linear model with an attached feature encoder."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.version = payload.get("version", "unknown")
        self.task = payload.get("task", "classification")
        self.threshold = float(payload.get("threshold", 0.5))
        self.encoder = FeatureEncoder.from_spec(payload["encoder"])
        self.coef = np.asarray(payload["coef"], dtype=float)
        self.intercept = float(payload["intercept"])
        if self.coef.size != self.encoder.n_features:
            raise ModelError(
                f"model has {self.coef.size} coefficients for "
                f"{self.encoder.n_features} encoded columns"
            )
        self.importances = payload.get("importances", {})

    @classmethod
    def load(cls, path: str | Path) -> "SimpleModel":
        file_path = Path(path)
        if not file_path.exists():
            raise ModelError(f"model file not found: {file_path}")
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelError(f"model file is not valid JSON: {file_path}") from exc
        if payload.get("format") != "drift-model/1":
            raise ModelError(
                f"unsupported model format {payload.get('format')!r}; expected 'drift-model/1'"
            )
        return cls(payload)

    def predict(self, table: Table) -> np.ndarray:
        matrix = self.encoder.transform(table)
        logits = matrix @ self.coef + self.intercept
        if self.task == "classification":
            return sigmoid(logits)
        return logits

    def save(self, path: str | Path) -> None:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(json.dumps(self.payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def build(
        cls,
        encoder: FeatureEncoder,
        coef: np.ndarray,
        intercept: float,
        *,
        task: str = "classification",
        version: str = "unknown",
        threshold: float = 0.5,
    ) -> "SimpleModel":
        coef = np.asarray(coef, dtype=float)
        importances = _aggregate_importances(encoder, coef)
        payload = {
            "format": "drift-model/1",
            "task": task,
            "version": version,
            "threshold": threshold,
            "encoder": encoder.spec,
            "coef": coef.tolist(),
            "intercept": float(intercept),
            "importances": importances,
        }
        return cls(payload)


def _aggregate_importances(encoder: FeatureEncoder, coef: np.ndarray) -> dict[str, float]:
    sizes = encoder.column_sizes()
    raw: dict[str, float] = {}
    offset = 0
    for item in encoder.spec["numeric"]:
        raw[item["name"]] = abs(float(coef[offset]))
        offset += sizes[item["name"]]
    for item in encoder.spec["categorical"]:
        width = sizes[item["name"]]
        raw[item["name"]] = float(np.max(np.abs(coef[offset : offset + width])))
        offset += width
    total = sum(raw.values())
    if total <= 0:
        return {k: 1.0 / max(len(raw), 1) for k in raw}
    return {k: v / total for k, v in raw.items()}


def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1.0,
    iters: int = 60,
) -> tuple[np.ndarray, float]:
    """Ridge-penalised logistic regression by Newton-Raphson (IRLS).

    Class-balanced by design: domain classification and the demo model both
    benefit from weighting the minority class equally.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n, d = X.shape
    design = np.hstack([np.ones((n, 1)), X])
    weights = np.ones(n)
    if 0 < y.mean() < 1:
        pos = float(y.mean())
        weights = np.where(y == 1, 0.5 / pos, 0.5 / (1.0 - pos))
    w = np.zeros(d + 1)
    reg = np.eye(d + 1) * l2
    reg[0, 0] = 0.0
    for _ in range(iters):
        p = sigmoid(design @ w)
        grad = design.T @ (weights * (y - p)) - reg @ w
        curvature = weights * np.clip(p * (1 - p), 1e-9, None)
        hessian = design.T @ (design * curvature[:, None]) + reg
        try:
            step = np.linalg.solve(hessian, grad)
        except np.linalg.LinAlgError:  # pragma: no cover - degenerate input
            break
        w += step
        if np.max(np.abs(step)) < 1e-7:
            break
    return w[1:], float(w[0])
