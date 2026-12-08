# Phase 13 — Optimization Experiment Report

## Status

Optimization experiments completed. The Phase 10 selected models remain unchanged.

Generated: 2026-12-07T07:27:06.237025+00:00

## Experiment design

- Separate experiments for Real Olist and Synthetic India
- Six HistGradientBoosting configurations per dataset
- Three expanding-window chronological folds
- 36 total fold evaluations
- Median imputation fitted separately inside each fold
- Timestamp used only for chronological ordering, not as a model feature
- Real Olist retained its log1p target transformation
- Synthetic India retained its original target scale
- No test partition or Phase 12 calibration data used during optimization

## Cross-validation results

### Real Olist

               candidate  mae_mean  mae_std  rmse_mean  r2_mean  bias_mean
  slower_more_iterations  128.4192  35.5884   215.3179   0.0513   -76.9477
fewer_leaves_regularized  128.4250  35.7860   215.3684   0.0511   -77.0932
        baseline_phase10  128.4676  35.5126   215.3490   0.0510   -76.8318
     larger_leaf_samples  128.5794  35.4527   215.4586   0.0499   -76.8436
         faster_learning  128.6045  35.2953   215.3333   0.0508   -76.5508
  higher_tree_complexity  128.8643  34.7910   215.4189   0.0496   -76.0544

The lowest mean MAE was obtained by `slower_more_iterations`, at
128.4192 hours, compared with the Phase 10 baseline at
128.4676 hours.

The difference is negligible, and the candidate does not provide a compelling
overall improvement. The existing Phase 10 Real Olist model is retained.

The later chronological folds show substantially higher errors and negative
bias. This indicates temporal instability that the tested parameter changes
did not resolve.

### Synthetic India

               candidate  mae_mean  mae_std  rmse_mean  r2_mean  bias_mean
fewer_leaves_regularized   17.1394   0.2352    24.3033   0.4740    -0.3430
  slower_more_iterations   17.2186   0.2547    24.4141   0.4692    -0.3205
        baseline_phase10   17.2307   0.2545    24.4426   0.4679    -0.3131
     larger_leaf_samples   17.2741   0.2868    24.5044   0.4652    -0.3480
         faster_learning   17.3011   0.2774    24.5274   0.4642    -0.3643
  higher_tree_complexity   17.4683   0.3129    24.7804   0.4530    -0.3368

The `fewer_leaves_regularized` candidate had the best mean CV MAE and improved
all three folds relative to the baseline. Its mean MAE improvement was modest.

## Secondary validation diagnostic — Synthetic India

This validation partition was already used in Phase 10 model selection.
Therefore, this comparison is a secondary diagnostic, not an independent
final evaluation.

| Metric | Phase 10 baseline | Candidate |
|---|---:|---:|
| MAE (hours) | 17.47642 | 17.43342 |
| RMSE (hours) | 24.82426 | 24.75551 |
| R² | 0.47238 | 0.47530 |
| Bias (hours) | -0.67636 | -0.68551 |

The candidate reduced validation MAE by
0.04300 hours, or
approximately
0.246%.

This improvement is too small to justify replacing the selected model and
repeating the calibration workflow. The Phase 10 Synthetic India model is
retained.

## Final model decisions

| Dataset | Retained model | Decision |
|---|---|---|
| Real Olist | HistGradientBoosting with log1p target | Retain Phase 10 baseline |
| Synthetic India | HistGradientBoosting on original target | Retain Phase 10 baseline |

No candidate model was promoted or saved.

## Limitations

- Real Olist represents Brazilian e-commerce carrier-to-customer transit duration,
  not a universal Indian pickup-to-delivery dataset.
- Synthetic India performance reflects the assumptions of the synthetic data
  generator, not measured courier performance in India.
- Chronological CV reveals temporal instability, particularly in Real Olist.
- The validation comparison is not an untouched holdout.
- No claim of guaranteed prediction interval coverage is made.

## Reproducibility files

- `ml/training/run_phase13_optimization_cv.py`
- `ml/training/compare_phase13_synthetic_validation.py`
- `ml/training/results/phase13/optimization_cv/phase13_optimization_cv_fold_metrics.csv`
- `ml/training/results/phase13/optimization_cv/phase13_optimization_cv_summary.csv`
- `ml/training/results/phase13/optimization_cv/phase13_optimization_cv_manifest.json`
- `ml/training/results/phase13/optimization_cv/phase13_synthetic_validation_comparison.csv`
- `ml/training/results/phase13/optimization_cv/phase13_synthetic_validation_comparison_predictions.csv`
- `ml/training/results/phase13/optimization_cv/phase13_synthetic_validation_manifest.json`

## Integrity

- Independent test partition accessed: No
- Phase 12 calibration data accessed: No
- Phase 10 selected model artifacts modified: No
- Phase 12 calibrated model artifacts modified: No
- Phase 13 explainability outputs modified: No
- Candidate model promoted: No
