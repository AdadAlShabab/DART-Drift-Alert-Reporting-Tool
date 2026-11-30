"""Shared feature encoding for multivariate drift and model scoring.

Numeric columns are standardised; categorical columns are one-hot encoded
against the levels observed in the reference data with an explicit ``<unseen>``
column so a brand-new category becomes a visible signal instead of an error.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from drift_alert.config import FeatureSpec
from drift_alert.data import Table

UNSEEN_TOKEN = "<unseen>"


class FeatureEncoder:
    """Fits a portable encoding spec and transforms tables with it."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec

    # -- fitting -------------------------------------------------------
    @classmethod
    def fit(
        cls,
        table: Table,
        features: Sequence[FeatureSpec],
        max_levels: int = 30,
        max_category_cardinality: int = 500,
    ) -> "FeatureEncoder":
        numeric: list[dict[str, Any]] = []
        categorical: list[dict[str, Any]] = []
        for feature in features:
            kind = table.kinds.get(feature.name)
            if kind == "numeric":
                values = table.numeric(feature.name)
                finite = values[np.isfinite(values)]
                if finite.size < 2:
                    continue
                mean = float(np.mean(finite))
                std = float(np.std(finite, ddof=1)) or 1.0
                numeric.append(
                    {
                        "name": feature.name,
                        "mean": mean,
                        "std": std,
                        "median": float(np.median(finite)),
                    }
                )
            elif kind in ("categorical", "boolean"):
                values = table.categorical(feature.name)
                counts: dict[str, int] = {}
                for value in values:
                    if value is None:
                        continue
                    counts[str(value)] = counts.get(str(value), 0) + 1
                if len(counts) > max_category_cardinality:
                    continue
                levels = [v for v, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_levels]]
                if not levels:
                    continue
                categorical.append({"name": feature.name, "levels": levels})

        sample: dict[str, Any] = {"numeric": numeric, "categorical": categorical}
        encoder = cls(sample)
        encoder._build_index()
        return encoder

    def _build_index(self) -> None:
        names: list[str] = []
        index: dict[str, list[int]] = {}
        for item in self.spec["numeric"]:
            index[item["name"]] = [len(names)]
            names.append(item["name"])
        for item in self.spec["categorical"]:
            cols = []
            for level in item["levels"]:
                cols.append(len(names))
                names.append(f"{item['name']}={level}")
            cols.append(len(names))
            names.append(f"{item['name']}={UNSEEN_TOKEN}")
            index[item["name"]] = cols
        self.spec["feature_names"] = names
        self.spec["column_index"] = index

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> "FeatureEncoder":
        encoder = cls(spec)
        if "column_index" not in spec or "feature_names" not in spec:
            encoder._build_index()
        return encoder

    # -- transforming --------------------------------------------------
    @property
    def feature_names(self) -> list[str]:
        return list(self.spec.get("feature_names", []))

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def transform(self, table: Table) -> np.ndarray:
        n = table.n_rows
        matrix = np.zeros((n, self.n_features), dtype=float)
        for item in self.spec["numeric"]:
            col = self.spec["column_index"][item["name"]][0]
            values = table.numeric(item["name"]) if table.has(item["name"]) else np.full(n, np.nan)
            missing = ~np.isfinite(values)
            with np.errstate(invalid="ignore"):
                scaled = (values - item["mean"]) / (item["std"] or 1.0)
            scaled[missing] = (item["median"] - item["mean"]) / (item["std"] or 1.0)
            matrix[:, col] = scaled
        for item in self.spec["categorical"]:
            values = table.categorical(item["name"]) if table.has(item["name"]) else np.full(n, None, dtype=object)
            cols = self.spec["column_index"][item["name"]]
            level_pos = {level: i for i, level in enumerate(item["levels"])}
            unseen_col = cols[-1]
            for row, value in enumerate(values):
                if value is None:
                    matrix[row, unseen_col] = 1.0
                    continue
                pos = level_pos.get(str(value))
                if pos is None:
                    matrix[row, unseen_col] = 1.0
                else:
                    matrix[row, cols[pos]] = 1.0
        return matrix

    def column_sizes(self) -> dict[str, int]:
        """Number of encoded columns per source feature (for importances)."""
        sizes: dict[str, int] = {}
        for item in self.spec["numeric"]:
            sizes[item["name"]] = 1
        for item in self.spec["categorical"]:
            sizes[item["name"]] = len(item["levels"]) + 1
        return sizes
