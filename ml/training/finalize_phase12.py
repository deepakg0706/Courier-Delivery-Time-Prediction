from pathlib import Path
from datetime import datetime, timezone
import json
import math
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
ML = ROOT / "ml"
RESULTS = ML / "training" / "results" / "phase12"
DOCS = ROOT / "documentation"

DOCS.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("PHASE 12 - FINAL REPORT AND VERIFICATION")
print("=" * 90)

# ---------------------------------------------------------
# 1. Verify actual existing files
# ---------------------------------------------------------

required_files = [
    ROOT / "ml/training/results/phase10/phase10_model_selection_manifest.json",
    ROOT / "ml/training/results/phase11/phase11_final_verification.json",

    RESULTS / "phase12_calibration_manifest.json",
    RESULTS / "phase12_interval_evaluation.json",
    RESULTS / "phase12_subgroup_coverage_summary.json",

    RESULTS / "real_olist_calibration_residuals.csv",
    RESULTS / "synthetic_india_calibration_residuals.csv",

    RESULTS / "phase12_monthly_interval_coverage.csv",
    RESULTS / "phase12_duration_interval_coverage.csv",

    RESULTS / "real_olist_validation_intervals.csv",
    RESULTS / "synthetic_india_validation_intervals.csv",

    ML / "artifacts/phase10_selected/real_olist/hist_gradient_boosting_log_target.joblib",
    ML / "artifacts/phase10_selected/synthetic_india/hist_gradient_boosting.joblib",

    ML / "artifacts/phase12_calibrated/real_olist/calibration_model.joblib",
    ML / "artifacts/phase12_calibrated/synthetic_india/calibration_model.joblib",
]

missing = [str(p) for p in required_files if not p.is_file()]

if missing:
    raise FileNotFoundError(
        "Missing required artifacts:\n" + "\n".join(missing)
    )

print("\nRequired artifacts verified:", len(required_files))

# ---------------------------------------------------------
# 2. Load and validate manifests
# ---------------------------------------------------------

def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)

phase10 = load_json(
    ROOT / "ml/training/results/phase10/phase10_model_selection_manifest.json"
)

phase11 = load_json(
    ROOT / "ml/training/results/phase11/phase11_final_verification.json"
)

calibration = load_json(
    RESULTS / "phase12_calibration_manifest.json"
)

evaluation = load_json(
    RESULTS / "phase12_interval_evaluation.json"
)

subgroups = load_json(
    RESULTS / "phase12_subgroup_coverage_summary.json"
)

json_count = 5

assert phase10["phase"] == 10
assert phase11["phase"] == 11
assert phase11["status"] == "passed"
assert calibration["phase"] == 12
assert evaluation["phase"] == 12
assert subgroups["phase"] == 12
assert subgroups["status"] == "completed"

assert calibration["validation_used"] is False
assert calibration["test_used"] is False
assert evaluation["test_data_accessed"] is False
assert evaluation["validation_used_for_calibration"] is False
assert subgroups["test_data_accessed"] is False
assert subgroups["calibration_quantiles_modified"] is False
assert subgroups["models_retrained"] is False

print("JSON files parsed:", json_count)
print("Phase 10 selection manifest: PASSED")
print("Phase 11 verification manifest: PASSED")
print("Phase 12 calibration manifest: PASSED")
print("Phase 12 interval evaluation: PASSED")
print("Phase 12 subgroup summary: PASSED")

# ---------------------------------------------------------
# 3. Verify model selection and calibration consistency
# ---------------------------------------------------------

expected_models = {
    "real_olist": {
        "model": "hist_gradient_boosting",
        "transformation": "log1p",
        "quantile": 399.6668351806784,
        "fit_rows": 54004,
        "calibration_rows": 13501,
        "validation_rows": 14466,
        "coverage": 0.9762892299184294,
        "mean_width": 576.4763602838019,
    },
    "synthetic_india": {
        "model": "hist_gradient_boosting",
        "transformation": "none",
        "quantile": 38.7377689327123,
        "fit_rows": 28000,
        "calibration_rows": 7000,
        "validation_rows": 7500,
        "coverage": 0.8910666666666667,
        "mean_width": 69.62642479884813,
    },
}

for dataset, expected in expected_models.items():
    selected = phase10["selected_models"][dataset]
    calibrated = calibration["models"][dataset]
    evaluated = evaluation["datasets"][dataset]

    assert selected["model"] == expected["model"]
    assert selected["target_transformation"] == expected["transformation"]
    assert calibrated["target_transformation"] == expected["transformation"]

    assert calibrated["fit_records"] == expected["fit_rows"]
    assert calibrated["calibration_records"] == expected["calibration_rows"]
    assert evaluated["calibration_records"] == expected["calibration_rows"]
    assert evaluated["validation_records"] == expected["validation_rows"]

    assert math.isclose(
        calibrated["absolute_error_quantile_hours"],
        expected["quantile"],
        rel_tol=1e-10,
    )

    assert math.isclose(
        evaluated["calibration_quantile_hours"],
        expected["quantile"],
        rel_tol=1e-10,
    )

    assert math.isclose(
        evaluated["validation_coverage"],
        expected["coverage"],
        rel_tol=1e-10,
    )

    assert math.isclose(
        evaluated["mean_interval_width_hours"],
        expected["mean_width"],
        rel_tol=1e-10,
    )

    assert calibrated["saved_model_smoke_test"] == "passed"
    assert calibrated["negative_calibration_prediction_count"] == 0
    assert evaluated["negative_prediction_count"] == 0
    assert evaluated["negative_lower_bound_count"] == 0

    print(f"{dataset}: calibration consistency PASSED")

# ---------------------------------------------------------
# 4. Verify residuals and subgroup reports
# ---------------------------------------------------------

olist_residuals = pd.read_csv(
    RESULTS / "real_olist_calibration_residuals.csv"
)

synthetic_residuals = pd.read_csv(
    RESULTS / "synthetic_india_calibration_residuals.csv"
)

monthly = pd.read_csv(
    RESULTS / "phase12_monthly_interval_coverage.csv"
)

duration = pd.read_csv(
    RESULTS / "phase12_duration_interval_coverage.csv"
)

assert len(olist_residuals) == 13501
assert len(synthetic_residuals) == 7000
assert len(monthly) == 8
assert len(duration) == 10

assert set(monthly["dataset"]) == {
    "real_olist", "synthetic_india"
}

assert set(duration["dataset"]) == {
    "real_olist", "synthetic_india"
}

for frame in [monthly, duration]:
    assert frame["coverage"].between(0, 1).all()
    assert (frame["records"] > 0).all()
    assert (frame["mean_interval_width_hours"] >= 0).all()

assert subgroups["monthly_analysis"]["datasets"]["real_olist"]["groups_below_90_percent"] == 0
assert subgroups["monthly_analysis"]["datasets"]["synthetic_india"]["groups_below_90_percent"] == 5
assert subgroups["duration_analysis"]["datasets"]["real_olist"]["groups_below_90_percent"] == 1
assert subgroups["duration_analysis"]["datasets"]["synthetic_india"]["groups_below_90_percent"] == 2

print("\nOlist calibration residuals:", len(olist_residuals))
print("Synthetic calibration residuals:", len(synthetic_residuals))
print("Monthly subgroup rows:", len(monthly))
print("Duration subgroup rows:", len(duration))
print("Subgroup validation: PASSED")

# ---------------------------------------------------------
# 5. Create final report
# ---------------------------------------------------------

report = """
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
"""

report_path = DOCS / "PHASE12_PREDICTION_CONFIDENCE_REPORT.md"

report_path.write_text(
    report.strip() + "\n",
    encoding="utf-8",
)

# ---------------------------------------------------------
# 6. Final verification manifest
# ---------------------------------------------------------

verification = {
    "phase": 12,
    "title": "Prediction Confidence and Intervals",
    "status": "passed",
    "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    "required_artifact_count": len(required_files),
    "missing_artifact_count": 0,
    "json_files_parsed": json_count,
    "calibration_residual_rows": {
        "real_olist": len(olist_residuals),
        "synthetic_india": len(synthetic_residuals),
    },
    "subgroup_report_rows": {
        "monthly": len(monthly),
        "duration": len(duration),
    },
    "nominal_coverage": 0.90,
    "calibration_quantiles_hours": {
        dataset: expected["quantile"]
        for dataset, expected in expected_models.items()
    },
    "validation_coverage": {
        dataset: expected["coverage"]
        for dataset, expected in expected_models.items()
    },
    "validation_mean_interval_width_hours": {
        dataset: expected["mean_width"]
        for dataset, expected in expected_models.items()
    },
    "independent_test_data_accessed_during_phase12": False,
    "models_retrained_during_finalization": False,
    "calibration_quantiles_modified_during_finalization": False,
    "selected_phase10_artifacts_modified": False,
    "report": str(report_path),
    "required_artifacts": [
        str(path.relative_to(ROOT))
        for path in required_files
    ],
}

verification_path = RESULTS / "phase12_final_verification.json"

verification_path.write_text(
    json.dumps(verification, indent=4),
    encoding="utf-8",
)

# ---------------------------------------------------------
# 7. Read-after-write verification
# ---------------------------------------------------------

saved_report = report_path.read_text(encoding="utf-8")
saved_verification = load_json(verification_path)

assert len(saved_report) > 5000
assert "Statistical limitations" in saved_report
assert "Final conclusion" in saved_report

assert saved_verification["status"] == "passed"
assert saved_verification["missing_artifact_count"] == 0
assert saved_verification["required_artifact_count"] == 15

print("\n" + "=" * 90)
print("PHASE 12 FINAL VERIFICATION")
print("=" * 90)
print("Required artifacts verified:", len(required_files))
print("JSON files parsed:", json_count)
print("Olist calibration residuals:", len(olist_residuals))
print("Synthetic calibration residuals:", len(synthetic_residuals))
print("Monthly subgroup rows:", len(monthly))
print("Duration subgroup rows:", len(duration))
print("Calibration consistency: PASSED")
print("Subgroup verification: PASSED")
print("Final report:", report_path)
print("Verification manifest:", verification_path)
print("Independent test data accessed during Phase 12: NO")
print("Models retrained during finalization: NO")
print("Calibration quantiles modified: NO")
print("Selected Phase 10 artifacts modified: NO")

print("\n" + "=" * 90)
print("PHASE 12 COMPLETED SUCCESSFULLY")
print("=" * 90)
