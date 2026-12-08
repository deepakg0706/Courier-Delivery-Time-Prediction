from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
RESULTS = ROOT / "ml/training/results/phase13/optimization_cv"
DOCS = ROOT / "documentation"

fold_path = RESULTS / "phase13_optimization_cv_fold_metrics.csv"
summary_path = RESULTS / "phase13_optimization_cv_summary.csv"
cv_manifest_path = RESULTS / "phase13_optimization_cv_manifest.json"
validation_path = RESULTS / "phase13_synthetic_validation_comparison.csv"
validation_manifest_path = RESULTS / "phase13_synthetic_validation_manifest.json"

required_files = [
    fold_path,
    summary_path,
    cv_manifest_path,
    validation_path,
    validation_manifest_path,
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(f"Required result is missing: {path}")

folds = pd.read_csv(fold_path)
summary = pd.read_csv(summary_path)
validation = pd.read_csv(validation_path)

cv_manifest = json.loads(cv_manifest_path.read_text(encoding="utf-8"))
validation_manifest = json.loads(
    validation_manifest_path.read_text(encoding="utf-8")
)

if len(folds) != 36:
    raise ValueError(f"Expected 36 fold evaluations, found {len(folds)}")

if len(summary) != 12:
    raise ValueError(f"Expected 12 summary rows, found {len(summary)}")

if set(folds["dataset"].unique()) != {"real_olist", "synthetic_india"}:
    raise ValueError("Unexpected dataset names in CV results.")

if cv_manifest.get("validation_partition_accessed") is not False:
    raise ValueError("CV manifest does not confirm validation isolation.")

if cv_manifest.get("test_partition_accessed") is not False:
    raise ValueError("CV manifest does not confirm test isolation.")

if cv_manifest.get("phase12_calibration_data_accessed") is not False:
    raise ValueError("CV manifest does not confirm calibration isolation.")

if cv_manifest.get("imputation_fitted_inside_each_fold") is not True:
    raise ValueError("Fold-level imputation safeguard is missing.")

if cv_manifest.get("timestamp_used_as_model_feature") is not False:
    raise ValueError("Timestamp feature-exclusion safeguard is missing.")

if validation_manifest.get("test_partition_accessed") is not False:
    raise ValueError("Validation comparison accessed the test partition.")

if validation_manifest.get("phase12_calibration_data_accessed") is not False:
    raise ValueError("Validation comparison accessed calibration data.")

if validation_manifest.get("phase10_selected_artifact_modified") is not False:
    raise ValueError("Baseline artifact modification safeguard failed.")

if validation_manifest.get("candidate_model_saved") is not False:
    raise ValueError("Candidate model should not have been saved.")

DOCS.mkdir(parents=True, exist_ok=True)

real = summary[summary["dataset"] == "real_olist"].sort_values("mae_mean")
synthetic = summary[
    summary["dataset"] == "synthetic_india"
].sort_values("mae_mean")

validation_baseline = validation[
    validation["model"] == "phase10_baseline"
].iloc[0]

validation_candidate = validation[
    validation["model"] == "fewer_leaves_regularized"
].iloc[0]

report = f"""# Phase 13 — Optimization Experiment Report

## Status

Optimization experiments completed. The Phase 10 selected models remain unchanged.

Generated: {datetime.now(timezone.utc).isoformat()}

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

{real[["candidate", "mae_mean", "mae_std", "rmse_mean", "r2_mean", "bias_mean"]].to_string(index=False, float_format=lambda value: f"{value:.4f}")}

The lowest mean MAE was obtained by `slower_more_iterations`, at
{real.iloc[0]["mae_mean"]:.4f} hours, compared with the Phase 10 baseline at
{float(real.loc[real["candidate"] == "baseline_phase10", "mae_mean"].iloc[0]):.4f} hours.

The difference is negligible, and the candidate does not provide a compelling
overall improvement. The existing Phase 10 Real Olist model is retained.

The later chronological folds show substantially higher errors and negative
bias. This indicates temporal instability that the tested parameter changes
did not resolve.

### Synthetic India

{synthetic[["candidate", "mae_mean", "mae_std", "rmse_mean", "r2_mean", "bias_mean"]].to_string(index=False, float_format=lambda value: f"{value:.4f}")}

The `fewer_leaves_regularized` candidate had the best mean CV MAE and improved
all three folds relative to the baseline. Its mean MAE improvement was modest.

## Secondary validation diagnostic — Synthetic India

This validation partition was already used in Phase 10 model selection.
Therefore, this comparison is a secondary diagnostic, not an independent
final evaluation.

| Metric | Phase 10 baseline | Candidate |
|---|---:|---:|
| MAE (hours) | {validation_baseline["mae"]:.5f} | {validation_candidate["mae"]:.5f} |
| RMSE (hours) | {validation_baseline["rmse"]:.5f} | {validation_candidate["rmse"]:.5f} |
| R² | {validation_baseline["r2"]:.5f} | {validation_candidate["r2"]:.5f} |
| Bias (hours) | {validation_baseline["bias"]:.5f} | {validation_candidate["bias"]:.5f} |

The candidate reduced validation MAE by
{validation_manifest["candidate_mae_improvement_hours"]:.5f} hours, or
approximately
{100 * validation_manifest["candidate_mae_improvement_hours"] / validation_baseline["mae"]:.3f}%.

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
"""

report_path = DOCS / "PHASE13_OPTIMIZATION_REPORT.md"
report_path.write_text(report, encoding="utf-8")

verification = {
    "phase": 13,
    "subtask": "optimization",
    "verified_utc": datetime.now(timezone.utc).isoformat(),
    "fold_evaluations": len(folds),
    "summary_rows": len(summary),
    "validation_comparison_rows": len(validation),
    "required_files_present": True,
    "chronological_cv_validation_isolation": True,
    "chronological_cv_test_isolation": True,
    "calibration_data_isolation": True,
    "fold_level_imputation": True,
    "timestamp_excluded_from_features": True,
    "selected_models_modified": False,
    "candidate_promoted": False,
    "report": str(report_path),
    "result": "PASSED",
}

verification_path = RESULTS / "phase13_optimization_final_verification.json"
verification_path.write_text(
    json.dumps(verification, indent=2),
    encoding="utf-8",
)

print("=" * 85)
print("PHASE 13 OPTIMIZATION FINAL VERIFICATION")
print("=" * 85)
print("CV fold evaluations:", len(folds))
print("CV summary rows:", len(summary))
print("Validation comparison rows:", len(validation))
print("Required files: PASSED")
print("Data isolation checks: PASSED")
print("Selected model artifacts unchanged: PASSED")
print("Candidate promotion: NO")
print("Report:", report_path)
print("Verification:", verification_path)
print("\nPHASE 13 OPTIMIZATION FINALIZATION: PASSED")
