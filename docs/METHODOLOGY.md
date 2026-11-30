# DART Methodology

This document explains exactly what DART (the Drift Alert Reporting Tool) computes, why each choice
was made, and how to challenge or tune it. Every threshold mentioned here is a
config key.

---

## 1. The baseline artifact

`drift baseline create` writes one portable `.zip`:

```
manifest.json     schema, per-feature summaries, correlations, model info,
                  reference predictions, calibration table
arrays.npz        quantile sketches, reference encoded matrix, PCA basis,
                  reconstruction-error sketch, embedding centroid
```

Design decisions:

- **No raw rows are required.** Numeric features become 2,001-point mid-quantile
  sketches, 20-bin display histograms, 10-bin PSI edges and a moment summary.
  Categorical features keep the 300 most frequent levels plus an `__other__`
  bucket. Text keeps top-500 tokens, token totals, length statistics and a
  centroid over 128-dimensional hashed embeddings.
- **Sketch precision.** A 2,001-point sketch approximates the reference CDF with
  error ≤ 1/2001 ≈ 0.0005. KS is computed against the sketch, while the p-value
  uses the real reference sample size, so the test is slightly conservative, not
  anti-conservative. PSI and Wasserstein use the same sketch/histogram.
- **One encoded sample is retained.** The domain classifier needs joint reference
  rows; the artifact keeps at most `sampling.reference_sample_rows` (default
  10,000) standardised/one-hot encoded rows with no identifiers. Set it to `0` to
  drop the domain classifier and the sample.
- **Versioning.** Artifacts are named `baseline-vNNN-<hash8>.zip` and tracked in
  `baselines/<name>/registry.json` with data hash, model version, row count,
  artifact SHA-256 and creation time. Re-creating with identical data + model
  reuses the existing version (content-addressed signature).
- **Data hash.** Order-independent SHA-256 over per-column sorted values, row
  count and schema, so re-shuffled files produce the same fingerprint.

---

## 2. Schema and quality gates

These run before statistics because bad data invalidates every downstream number.

| Check | Rule (defaults) | Severity |
|---|---|---|
| Missing training columns | any column in the fingerprint absent from the batch | critical |
| New columns | present live, absent in reference | info |
| Type change | >5% of a numeric column unparseable, or datetime unparseable | critical for model inputs, else warn |
| Null-rate spike | live − ref ≥ max(0.02, 0.5·ref) and ratio ≥ 1.5 | warn; critical ≥ 10 pts |
| Duplicates | exact duplicate row share > max(1%, 3× reference) | warn; critical > 20% (replayed feed) |
| Frozen timestamps | < 25% distinct timestamps | warn |
| Constant column | one distinct value | info if constant at training, else warn |
| Out of range | share outside declared `min`/`max` > 0.1% | warn; critical > 5% |
| Unit/scale change | median ratio within 20% of 10/100/1000/0.1/0.01/0.001, rescaled values ≥ 50% inside reference p10–p90, raw values ≥ 80% outside that band | critical |
| Stale feed | newest event older than `freshness.max_age_hours` | warn; critical > 3× |
| Volume | rows < 50% of `expected_rows_per_day × window` | warn; critical < 10% |
| Unseen categories | live share of never-seen categories > 0.5% | info, warn > 2% |

The target column is excluded from missing/null/type checks: absent labels are a
normal production state, not a data failure.

**Blocking** = critical checks on a column the model consumes, plus missing
columns and catastrophic volume. Blocking forces an *investigate* verdict because
statistics computed on a broken feed cannot be trusted. A critical unit bug in a
monitored-only column is still reported and actioned, but does not block the
model-drift verdict.

---

## 3. Univariate tests

Each feature gets one **primary** p-value so the multiple-testing correction is
honest. Supporting tests are shown for interpretation but are not used for FDR.

| Type | Primary test | Effect sizes reported |
|---|---|---|
| numeric | two-sample Kolmogorov–Smirnov | PSI, Wasserstein-1 (raw and in pooled SD), Cohen's d, median/p90 shift, share outside training range |
| categorical | Pearson chi-square on the aligned category table; Monte Carlo (1,000 multinomial draws from reference rates) when any expected count < 5 | PSI, Jensen–Shannon distance, Cramér's V, unseen-category rate, per-level rate changes |
| text | token-frequency chi-square over the reference top-200 tokens plus live top tokens and a tail bucket | token JS, tail-token rate change, document-length KS/PSI, centroid cosine distance with a reference-bootstrap null |

Details that matter:

- **Numeric PSI** uses 10 reference quantile bins. Bins are fixed from the
  reference, so a live mode outside the training range lands in the edge bin — the
  "share outside training range" effect makes that explicit.
- **Wasserstein** is the exact 1-D earth-mover distance between empirical CDFs,
  normalised by the reference standard deviation for interpretability.
- **Categorical chi-square** aligns the top reference levels and puts everything
  else (including unseen categories) into one bucket, with degrees of freedom
  `k − 1`. Unseen categories are also reported as their own effect.
- **Text vocabulary test** compares the live token distribution with reference
  token rates over shared vocabulary plus a tail bucket; Monte Carlo is used when
  counts are small.
- **Embedding distance** is cosine distance between the live and reference
  centroids, divided by the standard deviation of reference bootstrap centroids
  (40 resamples of 500 documents). The resulting z gives an approximate p-value;
  the effect-size gate prevents tiny-but-certain lexical shifts from dominating.
- **Small samples.** Below `thresholds.min_n` (30) numeric features report effect
  sizes without a p-value.

### Multiple testing

Benjamini–Hochberg step-up at `thresholds.fdr` (default 0.05) across all primary
p-values. Returned q-values are monotone adjusted p-values; a feature is
significant only if `q < fdr`. Correlation-pair tests get their own BH family.
Supporting p-values are never fed into the correction.

### Effect-size gates

A feature is **material** when its composite feature score is ≥
`thresholds.material_score` (20/100). The score is the maximum of normalised
effects:

- numeric: PSI/0.25, W1_SD/0.50, KS_D/0.30, |d|/0.50
- categorical: PSI/0.25, JS/0.20, unseen/0.05, Cramér's V/0.20
- text: token JS/0.15, tail-rate Δ/0.05, cosine distance/0.10, length PSI/0.25

Status labels: major (≥70, significant), moderate (≥45, significant), minor
(≥20, significant), *significant but immaterial* (significant, <20), *watch*
(material but not significant, e.g. small sample), none.

---

## 4. Multivariate drift

**Domain classifier.** A ridge logistic regression separates reference from live
rows on standardised numeric + one-hot encoded categorical features (the model's
encoder when available). Train/test split is stratified 60/40, AUC is computed on
the held-out 40%, with a 300-resample bootstrap CI. Permutation importance on the
test set (AUC lost when a column is shuffled) identifies the features driving the
separation. AUC 0.5 = indistinguishable; ≥ 0.60 notable; ≥ 0.75 strong in this
report's language. Linear separability is a deliberate, explainable choice.

**PCA reconstruction error.** A PCA basis is fitted on up to 20,000 standardised
reference rows, keeping enough components for 90% variance (2–20). Live rows are
projected and reconstructed; the per-row RMSE is compared with the reference
reconstruction-error sketch (KS). A rising ratio means live rows sit off the
reference manifold — new combinations of individually normal values.

**Correlation structure.** Spearman matrices (pairwise complete cases, up to 8,000
rows) are compared to the reference. Reported: mean |Δρ|, max |Δρ|, Frobenius norm,
and Fisher-z tests per pair with BH control. This catches dependency flips that
univariate tests cannot see.

Multivariate score = max(domain, PCA, correlation) mapped to 0–100.

---

## 5. Model-centric drift

**Prediction drift.** KS against the reference prediction sketch, PSI on reference
PSI edges, mean score shift, and (classification) the predicted-positive-rate
change with a two-proportion z-test and Wald CI.

**Label-free classification performance (CBPE).** At baseline creation, predicted
probabilities are binned into reference deciles; each bin records observed
accuracy and Brier score. At report time the live probabilities are mapped onto
the same bins, and the estimate is the live-bin-share-weighted reference accuracy.
The 95% CI comes from 400 bootstrap resamples of live rows. Assumption: the
confidence → correctness relationship is stable (covariate shift without concept
drift). The report prints this assumption verbatim.

**Label-free regression performance (DLE).** The reference error model (mean
absolute error and RMSE per predicted-value decile) is applied to the live
prediction distribution. Same interval and assumption logic.

**Delayed labels.** When the target column is present, real metrics (accuracy,
precision, recall, F1, AUC, Brier, logloss; MAE/RMSE/R² for regression) replace
the estimates. Label coverage is reported and, when < 50%, the report warns that
metrics describe the older, labeled slice only. Accuracy vs reference uses a
two-proportion test; the label-rate shift gets its own test.

**Importance weighting.** Feature importances come from the model file/baseline.
The univariate dimension score is the importance-weighted average of feature
scores; drift in a feature with zero importance contributes zero. The report still
shows that feature's drift, so a monitored-only column is not hidden.

---

## 6. Composite score and decision

Dimension scores:

- `univariate` = Σ (importance × feature score), importances normalised over model
  features (uniform if none).
- `model` = max(prediction PSI/0.25, rate Δ/0.05, accuracy drop/0.05, MAE ratio
  excess/0.25) × 100, capped; escalated to ≥ 65 when a performance drop is
  significant.
- `multivariate` = max of domain/PCA/correlation scores.
- `quality` = 100 if any critical check, otherwise 40–70 based on warnings.

Overall = weighted mean with weights univariate 0.40, model 0.30, multivariate
0.20, quality 0.10; unavailable dimensions are removed and weights renormalised.

Decision rules, in order:

1. Blocking quality failure → **investigate** (high severity).
2. Significant performance drop, or ≥ 2 top-importance features drifting
   material-moderately while prediction drift is present → **retrain**.
3. Overall ≥ `overall_retrain` (65) → **retrain**.
4. Overall ≥ `overall_investigate` (35), or any moderate/major feature drift, or
   domain AUC ≥ 0.60, or critical quality elsewhere → **investigate**.
5. Otherwise → **ignore**.

Each verdict is accompanied by plain-language reasons, a "what changed" narrative
and concrete actions, so a non-statistician can act without reading the tables.

---

## 7. Sampling, volume and reproducibility

- Inputs larger than `sampling.max_rows` (200,000) are deterministically sampled
  (`seed`) before analysis; the report records both source and analyzed row counts.
- The reference fingerprint may be built from the full training set; sketches are
  bounded in size regardless of row count.
- Every number in the report is reproducible from the artifact, batch and config.
  Runtime is dominated by the domain classifier and bootstraps; the 30k-row demo
  finishes in ~20 seconds on a laptop.

---

## 8. Known failure modes

| Situation | What happens | What to do |
|---|---|---|
| Feed schema changes wildly | schema checks block; drift tables may be empty | fix the pipeline, re-run |
| Very small live batch (< 100 rows) | p-values suppressed or unstable; "watch" statuses | wait for more data, use effect sizes |
| A rare category drives PSI | unseen-category check names it; PSI may be moderate | inspect per-level changes |
| Genuine 100× growth, not a unit bug | scale check may fire | confirm with the owning team; the report says "looks like a unit change" |
| Model file missing/mismatched | warning in the report; model-centric section skipped | fix `model.path` or export the encoder spec |
| Constant feature in production | constant-column check; no chi-square signal | drop it from monitoring |
| Concept drift without covariate drift | CBPE under-estimates the drop | rely on delayed labels |

---

## 9. Tuning guide

- Too many alerts? Raise `overall_retrain` or `material_score`, or set
  `alerts.min_severity: high`.
- Missing slow drifts? Lower `material_score` to 15 and `psi_major` to 0.20, or
  monitor weekly instead of daily.
- Different risk appetite for p-values? `fdr` 0.10 is more sensitive, 0.01 stricter.
- Small samples? Keep `min_n` at 30 or higher and lean on effect sizes.
- Domain classifier too slow on wide data? Reduce `reference_sample_rows`; it also
  reduces what is retained in the artifact.
