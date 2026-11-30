"""End-to-end test: synthetic data -> model -> baseline -> report."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from drift_alert.baseline import create_baseline, load_latest_baseline
from drift_alert.config import DriftConfig
from drift_alert.data import load_table
from drift_alert.demo import generate_demo_data, train_demo_model
from drift_alert.pipeline import run_report


def build_config(tmp: Path, data: dict) -> DriftConfig:
    raw = yaml.safe_load(Path("configs/demo.yaml").read_text(encoding="utf-8"))
    raw["source"]["path"] = data["live_path"]
    raw["reference"] = {"type": "csv", "path": data["reference_path"]}
    raw["model"]["path"] = str(tmp / "model.json")
    raw["baseline_dir"] = str(tmp / "baselines")
    raw["report"]["out_dir"] = str(tmp / "reports")
    raw["report"]["formats"] = ["html", "md", "json"]
    raw["alerts"]["channel"] = "none"
    return DriftConfig.from_dict(raw)


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data = generate_demo_data(
            cls.tmp / "data", seed=3, reference_rows=6000, live_rows=2600
        )
        cls.config = build_config(cls.tmp, cls.data)
        kinds = {f.name: f.kind for f in cls.config.features if f.kind}
        cls.reference = load_table(cls.config.reference, kinds=kinds)
        cls.model = train_demo_model(cls.reference, cls.config)
        cls.model.save(cls.config.model.path)
        cls.baseline, cls.created = create_baseline(cls.config, cls.reference)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_baseline_is_versioned_and_reusable(self) -> None:
        self.assertTrue(self.created)
        again, created_again = create_baseline(self.config, self.reference)
        self.assertFalse(created_again)
        self.assertEqual(again.version, self.baseline.version)
        loaded = load_latest_baseline(self.config)
        self.assertEqual(loaded.manifest["format"], "drift-baseline/2")
        self.assertIn("sketch__monthly_spend", loaded.arrays)
        self.assertIsNotNone(loaded.feature("message_text"))
        self.assertGreater(len(loaded.feature("plan")["categories"]), 2)

    def test_full_report(self) -> None:
        bundle = run_report(self.config)
        report = bundle.report
        verdict = report["verdict"]
        self.assertIn(verdict["decision"], {"retrain", "investigate"})
        self.assertGreater(verdict["n_features_tested"], 5)
        self.assertEqual(
            set(bundle.paths), {"html", "md", "json"}
        )
        for path in bundle.paths.values():
            self.assertTrue(Path(path).exists(), path)
        html_text = Path(bundle.paths["html"]).read_text(encoding="utf-8")
        self.assertIn("DART — Drift Alert Reporting Tool", html_text)
        self.assertTrue(html_text.rstrip().endswith("</html>"))
        self.assertGreaterEqual(html_text.count("<svg"), 5)
        self.assertNotIn("{_e(", html_text)
        payload = json.loads(Path(bundle.paths["json"]).read_text(encoding="utf-8"))
        self.assertEqual(payload["format"], "drift-report/1")
        self.assertIn("quality", payload)
        self.assertIn("univariate", payload)
        self.assertIn("model_centric", payload)

    def test_fdr_correction_is_consistent(self) -> None:
        bundle = run_report(self.config)
        features = bundle.report["univariate"]["features"]
        fdr = self.config.thresholds.fdr
        tested = [f for f in features if np.isfinite(f["primary_p"])]
        self.assertGreater(len(tested), 5)
        for feature in tested:
            self.assertGreaterEqual(feature["q_value"], feature["primary_p"] - 1e-12)
            self.assertLessEqual(feature["q_value"], 1.0)
            self.assertEqual(feature["significant"], feature["q_value"] < fdr)
        significant = [f for f in features if f["significant"]]
        self.assertEqual(
            len(significant),
            sum(1 for f in tested if f["q_value"] < fdr),
        )
        drifted = {f["feature"] for f in significant if f["material"]}
        self.assertTrue({"monthly_spend", "plan"} <= drifted)
        spend = next(f for f in features if f["feature"] == "monthly_spend")
        self.assertIn("KS", spend["test_choice"])

    def test_quality_flags_are_present(self) -> None:
        bundle = run_report(self.config)
        checks = bundle.report["quality"]["checks"]
        statuses = {c["id"]: c["status"] for c in checks}
        self.assertIn("schema.missing_columns", statuses)
        self.assertIn("quality.stale_feed", statuses)
        self.assertIn("quality.duplicates", statuses)
        scale = next(c for c in checks if c["id"] == "quality.scale_change")
        self.assertEqual(scale["status"], "critical")
        self.assertEqual(scale["column"], "lifetime_value")
        target = self.config.target.name
        self.assertTrue(
            all(
                c["status"] not in ("warn", "critical")
                for c in checks
                if c.get("column") == target
            )
        )

    def test_model_centric_sections(self) -> None:
        bundle = run_report(self.config)
        model = bundle.report["model_centric"]
        self.assertTrue(model["available"])
        self.assertIn("prediction_drift", model)
        self.assertGreater(model["prediction_drift"]["n"], 0)
        labels = model["label_analysis"]
        self.assertTrue(labels["available"])
        self.assertLess(labels["coverage"], 1.0)
        estimated = model["estimated_performance"]
        self.assertIn("accuracy_ci", estimated)
        self.assertLessEqual(estimated["accuracy_ci"][0], estimated["estimated_accuracy"])
        self.assertGreaterEqual(estimated["accuracy_ci"][1], estimated["estimated_accuracy"])
        self.assertLess(
            abs(estimated["estimated_accuracy"] - labels["metrics"]["accuracy"]), 0.05
        )


if __name__ == "__main__":
    unittest.main()
