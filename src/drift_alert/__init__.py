"""DART (Drift Alert Reporting Tool): production drift detection with an actionable report.

The package is intentionally split so that each stage can be tested and reused:

* :mod:`drift_alert.config`      -- typed configuration and validation
* :mod:`drift_alert.data`        -- loading, typing, sampling, hashing
* :mod:`drift_alert.stats`       -- dependency-light statistical primitives
* :mod:`drift_alert.baseline`    -- "training fingerprint" artifacts + versions
* :mod:`drift_alert.quality`     -- schema and data-quality gates
* :mod:`drift_alert.univariate`  -- per-feature tests with FDR correction
* :mod:`drift_alert.multivariate`-- domain classifier, PCA, correlation drift
* :mod:`drift_alert.model_centric`-- prediction/label drift, CBPE/DLE estimates
* :mod:`drift_alert.scoring`     -- composite score and recommendation
* :mod:`drift_alert.pipeline`    -- orchestration
* :mod:`drift_alert.reporting`   -- HTML / Markdown / JSON / console rendering
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
