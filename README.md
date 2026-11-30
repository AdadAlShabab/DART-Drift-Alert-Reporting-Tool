# DART — Drift Alert Reporting Tool

**DART tells you when your model's world has changed — and what to do about it.**

A model learns from yesterday's data, but production keeps moving: customer
behavior shifts, a pipeline starts sending cents instead of dollars, or a whole
category disappears. The model keeps making confident predictions while quietly
getting worse. DART catches that before your users or your metrics do.

DART saves a compact picture (a "fingerprint") of the training data, compares
every new batch of production data against it, and writes one plain report that
answers three questions:

1. **Has the data drifted?**
2. **What changed, and does it actually matter for this model?**
3. **Should we retrain, investigate, or ignore it?**

### Why it's useful

- **Catches silent model rot.** Accuracy often falls long before anyone reports a
  problem. DART spots the change in the input data that causes it.
- **Separates real drift from noise.** Every feature gets a suitable statistical
  test, false discoveries are controlled, and effect sizes show whether a
  difference is big enough to act on.
- **Finds pipeline bugs, not just drift.** Unit changes (dollars to cents),
  missing columns, null spikes, stale feeds and duplicate rows are called out
  with the exact column and cause.
- **Estimates performance without waiting for labels.** When outcomes arrive late,
  DART gives a label-free accuracy estimate with a confidence interval, then
  confirms it when real labels land.
- **Turns analysis into a decision.** You get a clear RETRAIN / INVESTIGATE /
  IGNORE verdict, a 0–100 drift score, and a short list of recommended actions.

### Benefits

- **One report, one decision.** No dashboards to wire up or metrics to interpret
  alone — HTML, Markdown and JSON are produced in a single run.
- **Lightweight.** Only numpy and PyYAML are required; the HTML report is
  self-contained, with inline charts and no external services.
- **Private by design.** The baseline stores statistical summaries, not raw
  training rows, so sensitive data does not need to be kept around.
- **Honest statistics.** One primary test per feature, Benjamini–Hochberg FDR
  control, effect sizes beside every p-value, and documented assumptions.
- **Fits real workflows.** Reads CSV, Parquet, PostgreSQL and S3, versions every
  baseline, and can send alerts to Slack, Discord, a webhook, ntfy or email.
- **Fast to try.** One command generates a realistic demo incident and a full
  report in about 20 seconds.

No external services, no plotting stack, no raw training data required.

---

## Quickstart (under 5 minutes)

```bash
git clone https://github.com/AdadAlShabab/DART-Drift-Alert-Reporting-Tool.git
cd DART-Drift-Alert-Reporting-Tool
make demo
```

`make demo` installs the package (numpy + PyYAML only), generates a synthetic
support-churn incident, fits the demo model, builds a versioned baseline and
writes a full report. It takes about 20 seconds, then prints the verdict and the
report path:

```
 Decision      : RETRAIN  (Retrain recommended)
 Drift score   : 87/100
 ...
 Open the report: reports/drift_report.html
```

**Windows / no GNU make:**

```bash
python -m pip install -e .
python -m drift_alert demo --out reports
```

**Docker:**

```bash
docker build -t dart .
docker run --rm -v "$PWD/reports:/app/reports" dart
```

Outputs land in `reports/`:

| File | Purpose |
|---|---|
| `drift_report.html` | self-contained report with inline SVG charts (share it, print it) |
| `drift_report.md` | same content for tickets / PR comments |
| `drift_report.json` | machine-readable, every number and test result |

---

## What it checks

**1. Training fingerprint (baseline).** `drift baseline create` snapshots the
reference data into a versioned, portable `.zip`: per-feature quantile sketches,
histograms, category frequencies, correlations, missing rates, schema, row count,
PCA basis, text vocabulary/embedding centroid, model importances and reference
predictions. Raw training rows are not required afterwards.

**2. Schema & data-quality gates** (before any statistics): missing/new columns,
type changes, null-rate spikes, duplicates, constant columns, out-of-range values,
unit/scale changes (dollars → cents), unseen categories, stale or frozen feeds,
row-volume anomalies.

**3. Univariate drift**, with automatic test selection:
numeric → two-sample KS + Wasserstein + PSI; categorical → chi-square (Monte
Carlo when counts are small) + Jensen-Shannon + PSI + unseen rate; text →
vocabulary chi-square + token JS + document-length KS/PSI + hashed-embedding
centroid distance.

**4. Multivariate drift**: reference-vs-live domain classifier (AUC + permutation
importances), PCA reconstruction error, correlation-structure change (Fisher z per
pair, FDR-controlled).

**5. Model-centric drift**: prediction distribution shift, predicted-rate shift,
delayed-label metrics, and label-free performance estimation (CBPE for
classification, DLE for regression) with bootstrap confidence intervals, plus a
feature-importance-weighted drift score.

**6. Statistical honesty**: one primary p-value per feature, Benjamini-Hochberg
FDR across features, effect sizes reported next to p-values and used for the
decision, sampling documented, and no "significant therefore important" shortcuts.

---

## The demo incident

The synthetic batch contains a realistic mix of real drift and pipeline bugs:

| Injected change | What the report does |
|---|---|
| `monthly_spend` +28%, `days_since_login` +3 days | major univariate drift (PSI 0.19 / 0.85) |
| Plan mix shifts; new `trial_pass` category 5.1% | new-category check + major categorical drift |
| Support messages shift toward refunds/cancellations | vocabulary chi-square + token JS + embedding distance |
| `satisfaction` nulls 2% → 8%, 0.3% out-of-range | null-rate spike + out-of-range warnings |
| `lifetime_value` emitted in cents (×100) | critical unit-change check with the exact factor |
| 1.2% duplicated rows, feed 30h old (budget 26h) | duplicate + freshness warnings |
| 7-day delayed labels on 62% of rows | real metrics on the older slice, CBPE on all rows |

Verdict: **retrain** (estimated accuracy 76.2% → 72.8%, 95% CI 72.5–73.1; delayed
labels confirm 73.1%), with pipeline fixes listed as separate actions.

---

## CLI

```bash
drift demo [--out reports] [--seed 7] [--reference-rows 30000] [--live-rows 12000]

drift baseline create --config configs/demo.yaml [--reference PATH] \
    [--notes "retrained 2026-11-30"] [--force] [--prune 5]
drift baseline list  --config configs/demo.yaml
drift baseline show  --config configs/demo.yaml [--version 3]

drift report --config configs/demo.yaml \
    [--live PATH] [--labels PATH] [--version N] [--out DIR] \
    [--send-alerts] [--fail-on retrain|investigate] [--quiet]

drift version
```

`--fail-on retrain` exits with status 1 when the verdict is retrain (2 for
investigate), which makes the command usable directly in cron and CI.
Exit status 2 also covers configuration/data errors.

`--labels` points at a CSV with the target column, aligned row-for-row with the
batch; it is meant for delayed labels arriving after the feature batch.

---

## Configuration

YAML, validated with helpful errors. `${VAR}` and `${VAR:-default}` are expanded
so secrets stay in the environment.

```yaml
name: support-churn
reference: { type: csv, path: data/reference.csv }
source:    { type: csv, path: data/live.csv }   # also: parquet | postgres | s3 | jsonl
time_column: event_ts
cadence_hours: 24
expected_rows_per_day: 800

features:
  - { name: monthly_spend, kind: numeric, min: 0, unit: USD }
  - { name: plan, kind: categorical }
  - { name: message_text, kind: text }

target: { name: churned, task: classification, positive_label: 1, delay_days: 7 }
model:  { path: data/model.json, version: churn-logreg-2026.11,
          task: classification, threshold: 0.5 }
freshness: { column: event_ts, max_age_hours: 26 }

thresholds:
  fdr: 0.05
  psi_moderate: 0.10
  psi_major: 0.25
  material_score: 20
  overall_retrain: 65
  overall_investigate: 35
  domain_auc_notable: 0.60
  perf_drop_significant: 0.02

alerts:   { channel: webhook, webhook_url: "${DRIFT_ALERT_WEBHOOK:-}", dry_run: true }
report:   { out_dir: reports, formats: [html, md, json] }
sampling: { max_rows: 200000, seed: 7, reference_sample_rows: 10000 }
```

**Target environment this is tuned for:** mixed tabular + text + timestamps,
CSV/Parquet/Postgres/S3 sources, classification (probability output), labels
delayed by 7 days, ~100k rows/day (sampled to 200k per report), daily cadence,
webhook alerts, Python 3.11+ / Docker. Every part of that is configuration, not
code.

### Model format

If you want prediction drift and CBPE, export a linear/probabilistic model to
`drift-model/1` JSON (see `data/model.json` after `make demo`): feature encoder
spec, coefficients, intercept, threshold, importances. For other model types,
score the batch upstream and point `target`/`source` at the predictions — the
report will still do feature, quality and multivariate drift.

---

## How the verdict is decided

Dimension scores (univariate, model, multivariate, quality) combine with weights
40/30/20/10 (renormalised when a dimension is unavailable), but the decision is
rule-based and printed in the report:

1. **Investigate** when a blocking data-quality failure hits a model input
   (missing column, type change, unit change, stale feed on a model feature).
   Drift numbers are not trustworthy until the pipeline is fixed.
2. **Retrain** when performance degradation is statistically significant, or when
   two or more of the model's most important features drift materially *and* the
   prediction distribution moved.
3. **Retrain** when the composite score is ≥ 65.
4. **Investigate** when the composite score is ≥ 35, a feature shows moderate/major
   drift, the domain-classifier AUC is ≥ 0.60, or there are quality warnings.
5. **Ignore** otherwise — and if features are statistically significant but
   immaterial, the report says so explicitly ("large sample, tiny effect").

Quality failures on columns the model does not consume are reported as critical
findings and actions, but they do not block the drift verdict.

---

## Statistical honesty, in plain terms

- **FDR control.** Each feature contributes one primary p-value; Benjamini-Hochberg
  is applied across features (`thresholds.fdr`, default 5%). Supporting tests are
  labelled as supporting, not used to inflate significance.
- **Effect sizes, not just p-values.** With 100k rows almost anything is
  "significant". A feature is only *material* when PSI, Wasserstein, Cohen's d or
  JS crosses a practical threshold; the verdict requires materiality.
- **Sketches, not raw data.** Reference distributions are 2,001-point quantile
  sketches. KS is accurate to ~1/2001 in the CDF and p-values use the original
  reference sample size. The demo's 30k-row reference produces a ~330 KB artifact.
- **Sampling is visible.** Batches above `sampling.max_rows` are deterministically
  sampled and the report says so; p-values describe the analyzed sample.
- **Label-free estimates are directional.** CBPE assumes stable calibration under
  covariate shift; it is reported with a 95% bootstrap CI and an explicit
  assumption note. Delayed labels override it when available.
- **Drift ≠ degradation.** The report separates "the input distribution moved"
  from "the model got worse", and the verdict uses both.

The full derivations, thresholds and formulas are in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md).

---

## Data sources

| Type | Config | Extra |
|---|---|---|
| CSV / CSV.GZ | `type: csv, path: ...` | none (default) |
| Parquet | `type: parquet, path: ...` | `pip install 'drift-alert-report[parquet]'` |
| PostgreSQL | `type: postgres, url: $DSN, query: SELECT ...` | `pip install 'drift-alert-report[postgres]'` |
| S3 / MinIO | `type: s3, url: s3://bucket/key.csv` | `pip install 'drift-alert-report[s3]'` |
| JSONL | `type: jsonl, path: ...` | none |

Delimited files get delimiter sniffing, null-token handling and type inference
(numeric codes with few distinct values become categorical, ISO timestamps become
datetimes, long free text becomes text).

---

## Alerts

Channels: `slack`, `discord`, `webhook` (JSON payload), `ntfy`, `email`
(SMTP + `SMTP_PASSWORD` env var), or `none`.

Alerts are **dry-run by default**: the report shows the preview but nothing is
sent. Deliver with `alerts.dry_run: false` or `drift report --send-alerts`.
`alerts.min_severity` suppresses low-severity noise. Alert failures are returned
in the report, never raised.

---

## Production usage

```cron
# Daily at 06:00; exits 1 on retrain so the job shows red
0 6 * * * cd /srv/drift && python -m drift_alert report \
  --config configs/prod.yaml --fail-on retrain
```

- One baseline per model version: run `drift baseline create` after every
  retrain, with `--notes` recording the release. Old artifacts can be pruned with
  `--prune N`.
- Baselines are content-addressed: re-running `create` on identical data and model
  reuses the version instead of creating a new one.
- Reports are reproducible from the baseline artifact + live batch + config.

---

## Project layout

```
src/drift_alert/
  config.py        typed YAML config + validation
  data.py          loaders, typing, sampling, hashing
  stats.py         KS, Wasserstein, PSI, JS, chi-square, AUC, bootstrap primitives
  corrections.py   Benjamini-Hochberg, bootstrap, Monte-Carlo chi-square
  baseline.py      fingerprint build/save/load + version registry
  quality.py       schema and data-quality gates
  univariate.py    per-feature tests, effect sizes, FDR
  multivariate.py  domain classifier, PCA, correlation drift
  model_centric.py prediction/label drift, CBPE/DLE estimates
  scoring.py       composite score + retrain/investigate/ignore
  pipeline.py      orchestration
  reporting/       HTML, Markdown, console, inline SVG
  alerts.py        webhook/Slack/Discord/ntfy/email
  demo.py          synthetic incident generator + demo runner
  cli.py           `drift` command
tests/             31 unit + end-to-end tests (stdlib unittest)
docs/METHODOLOGY.md
```

## Development

```bash
make test              # or: python -m unittest discover -s tests -t . -v
python -m drift_alert demo --seed 3 --reference-rows 6000 --live-rows 2600
```

The project has no dependency on pandas/scipy/scikit-learn; everything numerical
is numpy + the standard library, which keeps CI fast and installs small.

## Limitations (honest list)

- No sequential change-point test yet; the timeline shows per-day PSI but does not
  estimate an onset time statistically.
- Domain classifier and model are linear; very non-linear separations may be
  under-detected.
- Categorical reference summaries keep the top 300 levels (rest folded into
  `__other__`); text keeps the top 500 tokens. Rare-category drift is therefore
  coarser than headline categories.
- Text embeddings are lexical hashes, not semantic embeddings — good for vocabulary
  drift, not for paraphrase-level meaning.
- CBPE is for calibrated probabilistic classifiers; for other models, pass labels
  or predictions computed upstream.
- Drift detection does not retrain anything; it makes the recommendation.
- A de-identified sample of at most 10,000 encoded reference rows is kept in the
  baseline for the domain classifier. Set
  `sampling.reference_sample_rows: 0` to disable it.
