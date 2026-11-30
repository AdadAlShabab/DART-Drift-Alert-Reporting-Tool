"""Schema / data-quality gate tests."""

from __future__ import annotations

import unittest

import numpy as np

from drift_alert.config import DriftConfig
from drift_alert.data import Table
from drift_alert.quality import duplicate_rate, run_quality_checks


def make_config() -> DriftConfig:
    return DriftConfig.from_dict(
        {
            "name": "test",
            "time_column": "event_ts",
            "cadence_hours": 24,
            "features": [
                {"name": "age", "kind": "numeric", "min": 0, "max": 100},
                {"name": "spend", "kind": "numeric"},
                {"name": "plan", "kind": "categorical"},
                {"name": "promo", "kind": "categorical"},
            ],
            "target": {"name": "y", "task": "classification"},
            "freshness": {"column": "event_ts", "max_age_hours": 24},
        }
    )


def make_baseline() -> dict:
    return {
        "meta": {"row_count": 1000, "duplicate_rate": 0.0},
        "schema": {
            "columns": [
                {"name": "age", "kind": "numeric", "missing_rate": 0.0},
                {"name": "spend", "kind": "numeric", "missing_rate": 0.0},
                {"name": "plan", "kind": "categorical", "missing_rate": 0.0},
                {"name": "promo", "kind": "categorical", "missing_rate": 0.0},
                {"name": "event_ts", "kind": "datetime", "missing_rate": 0.0},
                {"name": "y", "kind": "numeric", "missing_rate": 0.0},
            ]
        },
        "features": {
            "age": {
                "kind": "numeric",
                "summary": {"median": 40.0, "min": 18.0, "max": 65.0, "n_obs": 1000},
            },
            "promo": {"kind": "categorical", "n_unique": 1, "n_obs": 1000, "categories": [{"value": "0", "count": 1000}]},
            "plan": {
                "kind": "categorical",
                "n_unique": 3,
                "n_obs": 1000,
                "categories": [
                    {"value": "free", "count": 500},
                    {"value": "pro", "count": 500},
                ],
            },
        },
    }


def make_table() -> Table:
    n = 200
    rng = np.random.default_rng(0)
    now = 1_800_000_000.0
    return Table(
        {
            "age": rng.normal(40, 5, n),
            "spend": rng.lognormal(4, 0.3, n),
            "plan": np.array(["free"] * 100 + ["pro"] * 100, dtype=object),
            "promo": np.array(["0"] * n, dtype=object),
            "event_ts": np.full(n, now - 3600.0),
            "y": rng.integers(0, 2, n).astype(float),
        },
        {
            "age": "numeric",
            "spend": "numeric",
            "plan": "categorical",
            "promo": "categorical",
            "event_ts": "datetime",
            "y": "numeric",
        },
        {"coerce_failures": {}},
    )


class QualityChecksTest(unittest.TestCase):
    def test_clean_batch_passes(self) -> None:
        config = make_config()
        result = run_quality_checks(config, make_baseline(), make_table(), now_epoch=1_800_000_000.0)
        statuses = {check["id"]: check["status"] for check in result["checks"]}
        self.assertEqual(statuses["schema.missing_columns"], "pass")
        self.assertEqual(statuses["quality.stale_feed"], "pass")
        self.assertFalse(result["blocking"])

    def test_missing_column_is_critical(self) -> None:
        config = make_config()
        table = make_table()
        del table.columns["plan"]
        result = run_quality_checks(config, make_baseline(), table, now_epoch=1_800_000_000.0)
        check = next(c for c in result["checks"] if c["id"] == "schema.missing_columns")
        self.assertEqual(check["status"], "critical")
        self.assertTrue(result["blocking"])

    def test_null_spike_and_out_of_range(self) -> None:
        config = make_config()
        table = make_table()
        age = table.columns["age"].copy()
        age[:80] = np.nan
        age[100] = 500.0
        table.columns["age"] = age
        result = run_quality_checks(config, make_baseline(), table, now_epoch=1_800_000_000.0)
        statuses = {check["id"]: check["status"] for check in result["checks"]}
        self.assertIn(statuses["quality.null_rate_spike"], {"warn", "critical"})
        self.assertIn(statuses["quality.out_of_range"], {"warn", "critical"})

    def test_missing_delayed_labels_are_not_a_null_spike(self) -> None:
        config = make_config()
        table = make_table()
        age = table.columns["age"].copy()
        age[:80] = np.nan
        table.columns["age"] = age
        y = table.columns["y"].astype(float)
        y[:120] = np.nan
        table.columns["y"] = y
        result = run_quality_checks(config, make_baseline(), table, now_epoch=1_800_000_000.0)
        statuses = {(c.get("column"), c["id"]): c["status"] for c in result["checks"]}
        self.assertIn(statuses[("age", "quality.null_rate_spike")], {"warn", "critical"})
        self.assertTrue(
            all(
                c["status"] not in ("warn", "critical")
                for c in result["checks"]
                if c.get("column") == "y"
            )
        )

    def test_stale_feed(self) -> None:
        config = make_config()
        table = make_table()
        table.columns["event_ts"] = table.columns["event_ts"] - 5 * 86400
        result = run_quality_checks(config, make_baseline(), table, now_epoch=1_800_000_000.0)
        check = next(c for c in result["checks"] if c["id"] == "quality.stale_feed")
        self.assertEqual(check["status"], "critical")

    def test_scale_change_detection(self) -> None:
        config = make_config()
        baseline = make_baseline()
        baseline["features"]["spend"] = {
            "kind": "numeric",
            "summary": {"median": 60.0, "min": 20.0, "max": 200.0, "n_obs": 1000},
        }
        table = make_table()
        table.columns["spend"] = table.columns["spend"] * 100
        result = run_quality_checks(config, baseline, table, now_epoch=1_800_000_000.0)
        check = next((c for c in result["checks"] if c["id"] == "quality.scale_change"), None)
        self.assertIsNotNone(check)
        self.assertEqual(check["status"], "critical")

    def test_duplicate_rate(self) -> None:
        table = make_table()
        self.assertAlmostEqual(duplicate_rate(table), 0.0)
        doubled = Table(
            {name: np.concatenate([values, values]) for name, values in table.columns.items()},
            dict(table.kinds),
        )
        self.assertAlmostEqual(duplicate_rate(doubled), 0.5)


if __name__ == "__main__":
    unittest.main()
