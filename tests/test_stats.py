"""Unit tests for the statistical primitives."""

from __future__ import annotations

import math
import unittest

import numpy as np

from drift_alert.corrections import benjamini_hochberg
from drift_alert.stats import (
    auc_score,
    brier_score,
    chi2_sf,
    cohens_d,
    histogram_counts,
    js_distance,
    ks_2samp,
    psi,
    quantile_sketch,
    rankdata,
    spearman,
    two_proportion_test,
    wasserstein_1d,
)


class SpecialFunctionsTest(unittest.TestCase):
    def test_chi2_sf_matches_published_critical_values(self) -> None:
        self.assertAlmostEqual(chi2_sf(3.841458820694124, 1), 0.05, places=4)
        self.assertAlmostEqual(chi2_sf(5.991464547107979, 2), 0.05, places=4)
        self.assertAlmostEqual(chi2_sf(11.070497693516351, 5), 0.05, places=4)
        self.assertAlmostEqual(chi2_sf(0.0, 3), 1.0, places=6)

    def test_chi2_sf_nan_for_invalid(self) -> None:
        self.assertTrue(math.isnan(chi2_sf(-1.0, 2)))
        self.assertTrue(math.isnan(chi2_sf(1.0, 0)))


class TwoSampleTestsTest(unittest.TestCase):
    def test_ks_identical_samples(self) -> None:
        rng = np.random.default_rng(0)
        values = rng.normal(size=2000)
        d_stat, p_value = ks_2samp(values, values)
        self.assertAlmostEqual(d_stat, 0.0, places=12)
        self.assertGreater(p_value, 0.9)

    def test_ks_detects_shift(self) -> None:
        rng = np.random.default_rng(1)
        a = rng.normal(0, 1, 4000)
        b = rng.normal(1.0, 1, 4000)
        d_stat, p_value = ks_2samp(a, b)
        self.assertGreater(d_stat, 0.3)
        self.assertLess(p_value, 1e-20)

    def test_wasserstein_shift_is_one_unit(self) -> None:
        a = np.arange(1000, dtype=float)
        b = a + 1.0
        self.assertAlmostEqual(wasserstein_1d(a, b), 1.0, places=6)

    def test_wasserstein_identical(self) -> None:
        values = np.linspace(-3, 3, 500)
        self.assertAlmostEqual(wasserstein_1d(values, values), 0.0, places=12)

    def test_psi_rules_of_thumb(self) -> None:
        rates = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(psi(rates, rates), 0.0, places=10)
        shifted = np.array([0.3, 0.3, 0.2, 0.2])
        self.assertGreater(psi(rates, shifted), 0.1)

    def test_js_distance_bounds(self) -> None:
        p = np.array([0.5, 0.5])
        self.assertAlmostEqual(js_distance(p, p), 0.0, places=10)
        disjoint = js_distance(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        self.assertGreater(disjoint, 0.8)
        self.assertLessEqual(disjoint, 1.0)

    def test_quantile_sketch_reconstructs_quantiles(self) -> None:
        rng = np.random.default_rng(4)
        values = rng.exponential(size=10_000)
        sketch = quantile_sketch(values, 1001)
        self.assertEqual(sketch.size, 1001)
        self.assertAlmostEqual(float(np.quantile(values, 0.5)), float(np.quantile(sketch, 0.5)), delta=0.05)

    def test_histogram_folds_out_of_range(self) -> None:
        edges = np.array([0.0, 1.0, 2.0, 3.0])
        counts = histogram_counts(np.array([-5.0, 0.5, 1.5, 2.5, 99.0]), edges)
        # -5 folds into the first bin, 99 into the last bin
        self.assertEqual(counts.tolist(), [2.0, 1.0, 2.0])


class EffectSizeTest(unittest.TestCase):
    def test_cohens_d_sign_and_magnitude(self) -> None:
        rng = np.random.default_rng(2)
        a = rng.normal(0, 1, 5000)
        b = rng.normal(1, 1, 5000)
        self.assertAlmostEqual(cohens_d(a, b), 1.0, delta=0.1)
        self.assertLess(cohens_d(b, a), 0)

    def test_rankdata_handles_ties(self) -> None:
        ranks = rankdata([10, 20, 20, 30])
        self.assertEqual(ranks.tolist(), [1.0, 2.5, 2.5, 4.0])

    def test_spearman_monotonic(self) -> None:
        x = np.arange(50, dtype=float)
        self.assertAlmostEqual(spearman(x, x**3), 1.0, places=8)
        self.assertAlmostEqual(spearman(x, -x), -1.0, places=8)


class ClassificationTest(unittest.TestCase):
    def test_auc_perfect_and_random(self) -> None:
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5, places=12)

    def test_brier(self) -> None:
        y = np.array([0.0, 1.0])
        self.assertAlmostEqual(brier_score(y, np.array([0.0, 1.0])), 0.0)
        self.assertAlmostEqual(brier_score(y, np.array([1.0, 0.0])), 1.0)

    def test_two_proportion_test(self) -> None:
        result = two_proportion_test(100, 1000, 160, 1000)
        self.assertAlmostEqual(result["diff"], 0.06, places=6)
        self.assertLess(result["p_value"], 1e-4)
        self.assertLess(result["ci_low"], 0.06)
        self.assertGreater(result["ci_high"], 0.06)


class MultipleTestingTest(unittest.TestCase):
    def test_bh_adjusts_and_preserves_nan(self) -> None:
        p_values = [0.01, 0.04, float("nan")]
        result = benjamini_hochberg(p_values, 0.05)
        self.assertAlmostEqual(result["q_values"][0], 0.02, places=10)
        self.assertAlmostEqual(result["q_values"][1], 0.04, places=10)
        self.assertTrue(math.isnan(result["q_values"][2]))
        self.assertTrue(result["rejected"][0])
        self.assertTrue(result["rejected"][1])
        self.assertFalse(result["rejected"][2])

    def test_bh_none_rejected_for_large_p(self) -> None:
        result = benjamini_hochberg([0.4, 0.6, 0.9], 0.05)
        self.assertFalse(result["rejected"].any())

    def test_bh_properties_hold_generally(self) -> None:
        rng = np.random.default_rng(7)
        p_values = rng.uniform(0, 1, 200)
        result = benjamini_hochberg(p_values, 0.05)
        q_values = result["q_values"]
        self.assertTrue(np.all(q_values >= p_values - 1e-12))
        self.assertTrue(np.all((q_values >= 0) & (q_values <= 1)))
        order = np.argsort(p_values)
        self.assertTrue(np.all(np.diff(q_values[order]) >= -1e-12))
        self.assertTrue(np.array_equal(result["rejected"], q_values < 0.05))


if __name__ == "__main__":
    unittest.main()
