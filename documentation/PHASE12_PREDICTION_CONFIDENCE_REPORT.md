# Phase 12 — Prediction Confidence and Intervals

## 1. Objective

This phase developed and evaluated prediction intervals for the
selected courier delivery-time regression models.

The nominal target interval coverage was 90%.

The intervals communicate uncertainty around a point prediction.
They do not guarantee that every future observation will fall
inside the interval.

## 2. Dataset definitions and limitations

### Real Olist Brazil

The Olist dataset represents Brazilian e-commerce deliveries
from 2016–2018.

Its target is the elapsed time from carrier handover to customer
delivery. The carrier handover timestamp is used as a proxy
because a universal warehouse pickup timestamp is unavailable.

This is carrier-to-customer transit duration, not verified
warehouse pickup-to-delivery duration.

### Synthetic India

The synthetic dataset contains generated Indian courier shipments.
Its target represents simulated pickup-to-delivery duration.

Its metrics describe performance on generated data. They are
not evidence of accuracy on actual Indian courier operations.

The datasets have different geographic contexts and target
definitions. Their results must remain separate.

## 3. Selected models

| Dataset | Model | Transformation |
|---|---|---|
| Real Olist | HistGradientBoosting | log1p / expm1 |
| Synthetic India | HistGradientBoosting | None |

The Phase 10 selected model artifacts were preserved.
Separate calibration-model copies were created.

## 4. Calibration methodology

Chronological split conformal calibration was performed using
the original training partition only.

- Earlier 80%: model fitting.
- Later 20%: calibration residuals.
- Absolute residuals: calibration scores.
- Finite-sample order statistic: ceil((n + 1) * 0.90).

No validation or independent test data was used to calculate
the calibration quantiles.

### Calibration sample sizes

| Dataset | Original training | Fit subset | Calibration subset |
|---|---:|---:|---:|
| Real Olist | 67,505 | 54,004 | 13,501 |
| Synthetic India | 35,000 | 28,000 | 7,000 |

### Calibration quantiles

| Dataset | 90% quantile |
|---|---:|
| Real Olist | 399.6668 hours |
| Synthetic India | 38.7378 hours |

The quantiles are dataset-specific and must not be interchanged.

## 5. Overall validation results

| Metric | Real Olist | Synthetic India |
|---|---:|---:|
| Nominal coverage | 90.00% | 90.00% |
| Empirical validation coverage | 97.6289% | 89.1067% |
| Mean interval width | 576.4764 h | 69.6264 h |
| Median interval width | 609.1684 h | 77.4755 h |
| Point prediction MAE | 95.2637 h | 17.4400 h |
| Point prediction RMSE | 151.8268 h | 24.8102 h |
| Point prediction R² | 0.2016 | 0.4730 |

These point-prediction metrics belong to the separate calibration
models fitted on the earlier 80% training subsets. They are not
the Phase 10 selected-model metrics or Phase 11 independent test
metrics.

### Real Olist interpretation

The empirical coverage exceeds the nominal target, but the
mean interval width is approximately 24 days.

The large calibration quantile is influenced by the long-tailed
residual distribution. The resulting intervals are conservative
overall but are not sufficiently precise for many applications.

### Synthetic India interpretation

Validation coverage is 89.1067%, slightly below the nominal 90%.

The mean interval width is approximately 2.9 days.

This is close to the target on this validation partition, but
does not establish guaranteed future or real-world coverage.

## 6. Monthly subgroup analysis

| Dataset | Month | Records | Coverage |
|---|---|---:|---:|
| Olist | 2018-04 | 2,944 | 97.3166% |
| Olist | 2018-05 | 6,925 | 97.1264% |
| Olist | 2018-06 | 4,597 | 98.5860% |
| Synthetic | 2026-05 | 427 | 87.1194% |
| Synthetic | 2026-06 | 2,059 | 89.5580% |
| Synthetic | 2026-07 | 2,116 | 88.7996% |
| Synthetic | 2026-08 | 2,150 | 89.3023% |
| Synthetic | 2026-09 | 748 | 89.3048% |

Olist exceeded 90% in all observed months, with wide intervals.

Synthetic India was below 90% in all five observed months.

## 7. Delivery-duration subgroup analysis

| Dataset | Actual duration group | Records | Coverage |
|---|---|---:|---:|
| Olist | 0–24 h | 218 | 100.00% |
| Olist | 24–72 h | 2,536 | 100.00% |
| Olist | 72–168 h | 5,001 | 100.00% |
| Olist | 168–336 h | 4,359 | 100.00% |
| Olist | 336–720 h | 2,147 | 93.5724% |
| Olist | 720 h+ | 205 | 0.00% |
| Synthetic | 0–24 h | 2,514 | 94.6301% |
| Synthetic | 24–72 h | 3,260 | 95.4908% |
| Synthetic | 72–168 h | 1,701 | 70.0176% |
| Synthetic | 168–336 h | 25 | 0.00% |

Olist failed to cover any of the 205 validation shipments in
the 720-hour-plus group. Its mean absolute error in that group
was approximately 742.29 hours.

Synthetic India coverage fell to approximately 70% in the
72–168-hour group. The 168–336-hour group has only 25 records;
its zero coverage is a warning, not a stable estimate.

Actual delivery duration is unknown at prediction time. These
groups are diagnostic evaluation categories, not input features
that can be used to select an interval before delivery.

## 8. Statistical limitations

Split-conformal finite-sample coverage relies on exchangeability
between calibration observations and future observations.

These datasets are chronological and exhibit temporal or
distributional differences. Exchangeability cannot be assumed
without qualification.

Therefore:

- 90% is a nominal target, not a guaranteed production rate.
- Validation coverage does not prove future coverage.
- Olist intervals are excessively wide.
- Extreme-duration shipments remain a serious weakness.
- Synthetic India metrics are not empirical Indian courier evidence.
- Small subgroup samples require cautious interpretation.

## 9. Recommendations

1. Investigate temporal drift and changing delivery patterns.
2. Evaluate time-aware calibration methods.
3. Investigate feature-conditional or duration-sensitive intervals.
4. Collect more real courier observations, especially long-duration
   shipments.
5. Monitor interval coverage and width after deployment.
6. Recalibrate only through a documented training and validation
   procedure.
7. Never tune calibration quantiles against the independent test set.
8. Disclose dataset origin and target semantics in the application.

## 10. Artifact locations

Calibration models:

- ml/artifacts/phase12_calibrated/real_olist/calibration_model.joblib
- ml/artifacts/phase12_calibrated/synthetic_india/calibration_model.joblib

Calibration residuals:

- ml/training/results/phase12/real_olist_calibration_residuals.csv
- ml/training/results/phase12/synthetic_india_calibration_residuals.csv

Manifests and reports:

- ml/training/results/phase12/phase12_calibration_manifest.json
- ml/training/results/phase12/phase12_interval_evaluation.json
- ml/training/results/phase12/phase12_monthly_interval_coverage.csv
- ml/training/results/phase12/phase12_duration_interval_coverage.csv
- ml/training/results/phase12/phase12_subgroup_coverage_summary.json

Validation interval predictions:

- ml/training/results/phase12/real_olist_validation_intervals.csv
- ml/training/results/phase12/synthetic_india_validation_intervals.csv

## 11. Final conclusion

Phase 12 successfully created separate chronological calibration
models and finite-sample conformal quantiles for both datasets.

The validation analysis showed near-target coverage for Synthetic
India and overly wide intervals for Real Olist. Both datasets also
have important subgroup weaknesses.

The resulting intervals are an uncertainty-estimation baseline,
not a guarantee of production coverage.

No independent test data was used to create or tune the intervals.
The Phase 10 selected models and calibration artifacts were preserved.
