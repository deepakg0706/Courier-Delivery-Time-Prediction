# Phase 11 - Independent Test Evaluation Report

## 1. Evaluation methodology

- Models were selected using chronological validation data.
- Independent chronological test partitions were evaluated after selection.
- Selected models were not retrained during test evaluation.
- Test results were not used for hyperparameter tuning or model selection.
- Test analysis in this report uses the saved test prediction files.
- All reported prediction errors are measured in hours.

## 2. Final test results

| Dataset | Selected model | Transformation | Test records | MAE (h) | RMSE (h) | R2 | P90 AE (h) | Bias (h) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| real_olist | hist_gradient_boosting | log1p | 14466 | 74.7089 | 105.9296 | 0.0470 | 142.5629 | 37.3433 |
| synthetic_india | hist_gradient_boosting | none | 7500 | 17.0603 | 24.3863 | 0.4824 | 39.8657 | -0.3570 |

## 3. Training, validation and test target distributions

### real_olist

| Split | Records | Mean (h) | Median (h) | Std (h) | P90 (h) | P95 (h) |
|---|---:|---:|---:|---:|---:|---:|
| Train | 67505 | 248.657 | 191.086 | 228.042 | 498.229 | 647.832 |
| Validation | 14466 | 196.614 | 152.439 | 169.926 | 405.763 | 506.812 |
| Test | 14466 | 136.460 | 123.660 | 108.515 | 244.690 | 314.379 |

### synthetic_india

| Split | Records | Mean (h) | Median (h) | Std (h) | P90 (h) | P95 (h) |
|---|---:|---:|---:|---:|---:|---:|
| Train | 35000 | 47.324 | 39.782 | 33.386 | 93.746 | 110.795 |
| Validation | 7500 | 48.060 | 40.334 | 34.178 | 96.808 | 112.980 |
| Test | 7500 | 47.452 | 38.827 | 33.899 | 95.977 | 112.150 |

## 4. Validation versus test performance

| Dataset | Validation MAE (h) | Test MAE (h) | Validation RMSE (h) | Test RMSE (h) |
|---|---:|---:|---:|---:|
| real_olist | 95.3850 | 74.7089 | 150.9947 | 105.9296 |
| synthetic_india | 17.4764 | 17.0603 | 24.8243 | 24.3863 |

## 5. Dataset-specific findings

### Real Olist Brazil

- Target: carrier handover to customer delivery.
- The test target mean is substantially lower than the training mean.
- Test R2 is low, indicating limited explained variance in the later period.
- Mean signed error is positive, indicating average overprediction.
- The model performs poorly on very long delivery durations.
- The dataset is Brazilian and does not establish Indian courier accuracy.

### Synthetic India

- Target: pickup to delivery.
- The test data is generated from a synthetic simulation.
- Test MAE is approximately 17 hours, with relatively small overall mean bias.
- Long-duration predictions remain less accurate than short and medium durations.
- These results do not establish performance on real Indian courier shipments.

## 6. Error analysis

Detailed monthly and actual-duration-range metrics are stored in:

- `test_monthly_errors.csv`
- `test_target_range_errors.csv`

The detailed prediction-level files are:

- `real_olist_test_predictions.csv`
- `synthetic_india_test_predictions.csv`

## 7. Important limitations

- Olist is a Brazilian e-commerce dataset, not an Indian courier dataset.
- Olist target semantics differ from the synthetic pickup-to-delivery target.
- Synthetic results are not empirical real-world evidence.
- Temporal distribution changes affect Olist model reliability.
- Extreme delivery delays are difficult for both selected models.
- A point prediction does not provide a calibrated uncertainty interval.
- R2, MAE and RMSE describe this dataset and period, not guaranteed future performance.

## 8. Final evaluation status

Both selected models completed independent chronological test evaluation.
The test partitions were not used for model selection or tuning.
No model was retrained using test data.

Next phase: Phase 12 - Prediction Confidence and Prediction Intervals.
