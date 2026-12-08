from pathlib import Path
import json
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
OUTPUT = ROOT / "ml" / "training" / "results" / "phase10"

overall_path = OUTPUT / "validation_residual_summary.csv"
monthly_path = OUTPUT / "validation_monthly_errors.csv"
residuals_path = OUTPUT / "validation_residuals.csv"
manifest_path = OUTPUT / "residual_analysis_manifest.json"

for path in [
    overall_path,
    monthly_path,
    residuals_path,
    manifest_path,
]:
    assert path.exists(), f"Missing output: {path}"
    assert path.stat().st_size > 0, f"Empty output: {path}"

overall = pd.read_csv(overall_path)
monthly = pd.read_csv(monthly_path)
residuals = pd.read_csv(residuals_path)

manifest = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

assert len(overall) == 10
assert len(residuals) == 109830
assert len(monthly) > 0

expected = {
    ("real_olist", "dummy_median"): 14466,
    ("real_olist", "random_forest"): 14466,
    ("real_olist", "extra_trees"): 14466,
    ("real_olist", "hist_gradient_boosting"): 14466,
    ("real_olist", "xgboost"): 14466,
    ("synthetic_india", "dummy_median"): 7500,
    ("synthetic_india", "random_forest"): 7500,
    ("synthetic_india", "extra_trees"): 7500,
    ("synthetic_india", "hist_gradient_boosting"): 7500,
    ("synthetic_india", "xgboost"): 7500,
}

actual = (
    residuals.groupby(["dataset", "model"])
    .size()
    .to_dict()
)

assert actual == expected, "Unexpected residual row counts"

assert residuals[
    ["actual_hours", "predicted_hours",
     "signed_error_hours", "absolute_error_hours"]
].notna().all().all()

assert (residuals["absolute_error_hours"] >= 0).all()
assert (overall["negative_prediction_count"] == 0).all()

assert manifest["test_partitions_used"] is False
assert manifest["total_model_evaluations"] == 10

print("Overall metrics: 10 rows - PASSED")
print("Monthly metrics: PASSED")
print("Residual rows: 109,830 - PASSED")
print("All 10 dataset/model groups: PASSED")
print("Residual values and error signs: PASSED")
print("Test partitions untouched: PASSED")

print("\n" + "=" * 75)
print("PHASE 10 STEP 2 OUTPUT VERIFICATION PASSED.")
print("=" * 75)
