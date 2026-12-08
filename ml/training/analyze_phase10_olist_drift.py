from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

SPLIT_DIR = ROOT / "ml" / "training" / "splits" / "real_olist"
OUTPUT_DIR = ROOT / "ml" / "training" / "results" / "phase10"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "actual_delivery_hours"

# Only training and validation files are read.
train = pd.read_csv(SPLIT_DIR / "train.csv")
validation = pd.read_csv(SPLIT_DIR / "validation.csv")

for frame in [train, validation]:
    frame["split_timestamp"] = pd.to_datetime(
        frame["split_timestamp"],
        errors="raise",
    )
    frame["calendar_month"] = (
        frame["split_timestamp"].dt.to_period("M").astype(str)
    )

assert len(train) == 67505
assert len(validation) == 14466

assert train["split_timestamp"].max() < (
    validation["split_timestamp"].min()
)

assert np.isfinite(train[TARGET]).all()
assert np.isfinite(validation[TARGET]).all()

distribution_rows = []

for split_name, frame in [
    ("train", train),
    ("validation", validation),
]:
    grouped = frame.groupby("calendar_month")[TARGET]

    for month, values in grouped:
        distribution_rows.append({
            "split": split_name,
            "calendar_month": month,
            "records": int(values.count()),
            "mean_hours": float(values.mean()),
            "median_hours": float(values.median()),
            "std_hours": float(values.std()),
            "p90_hours": float(values.quantile(0.90)),
            "p95_hours": float(values.quantile(0.95)),
            "minimum_hours": float(values.min()),
            "maximum_hours": float(values.max()),
        })

distribution = pd.DataFrame(distribution_rows)

overall_rows = []

for split_name, frame in [
    ("train", train),
    ("validation", validation),
]:
    values = frame[TARGET]

    overall_rows.append({
        "split": split_name,
        "records": len(frame),
        "mean_hours": float(values.mean()),
        "median_hours": float(values.median()),
        "std_hours": float(values.std()),
        "p90_hours": float(values.quantile(0.90)),
        "p95_hours": float(values.quantile(0.95)),
        "minimum_hours": float(values.min()),
        "maximum_hours": float(values.max()),
    })

overall = pd.DataFrame(overall_rows)

residual_path = OUTPUT_DIR / "validation_residuals.csv"
residuals = pd.read_csv(residual_path)

hgb = residuals[
    (residuals["dataset"] == "real_olist")
    & (residuals["model"] == "hist_gradient_boosting")
].copy()

xgb = residuals[
    (residuals["dataset"] == "real_olist")
    & (residuals["model"] == "xgboost")
].copy()

assert len(hgb) == 14466
assert len(xgb) == 14466

for frame in [hgb, xgb]:
    frame["split_timestamp"] = pd.to_datetime(
        frame["split_timestamp"],
        errors="raise",
    )
    frame["calendar_month"] = (
        frame["split_timestamp"].dt.to_period("M").astype(str)
    )

error_rows = []

for model_name, frame in [
    ("hist_gradient_boosting", hgb),
    ("xgboost", xgb),
]:
    for month, group in frame.groupby("calendar_month"):
        error_rows.append({
            "model": model_name,
            "calendar_month": month,
            "records": len(group),
            "actual_mean_hours": float(
                group["actual_hours"].mean()
            ),
            "predicted_mean_hours": float(
                group["predicted_hours"].mean()
            ),
            "mae_hours": float(
                group["absolute_error_hours"].mean()
            ),
            "rmse_hours": float(
                np.sqrt(
                    np.mean(
                        group["signed_error_hours"] ** 2
                    )
                )
            ),
            "mean_signed_error_hours": float(
                group["signed_error_hours"].mean()
            ),
            "median_signed_error_hours": float(
                group["signed_error_hours"].median()
            ),
        })

error_analysis = pd.DataFrame(error_rows)

distribution_path = (
    OUTPUT_DIR / "olist_monthly_target_distribution.csv"
)
overall_path = (
    OUTPUT_DIR / "olist_train_validation_target_summary.csv"
)
error_path = (
    OUTPUT_DIR / "olist_validation_monthly_model_bias.csv"
)

distribution.to_csv(distribution_path, index=False)
overall.to_csv(overall_path, index=False)
error_analysis.to_csv(error_path, index=False)

report = {
    "phase": 10,
    "step": 3,
    "analysis": "olist_temporal_drift",
    "splits_read": ["train", "validation"],
    "test_partition_read": False,
    "training_records": len(train),
    "validation_records": len(validation),
    "models_analyzed": [
        "hist_gradient_boosting",
        "xgboost",
    ],
    "outputs": {
        "monthly_target_distribution": str(distribution_path),
        "overall_target_summary": str(overall_path),
        "validation_monthly_model_bias": str(error_path),
    },
}

manifest_path = OUTPUT_DIR / "olist_temporal_drift_manifest.json"
manifest_path.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8",
)

print("\n" + "=" * 80)
print("OLIST TRAINING VS VALIDATION TARGET DISTRIBUTION")
print("=" * 80)

print(
    overall.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )
)

print("\n" + "=" * 80)
print("MONTHLY TARGET DISTRIBUTION")
print("=" * 80)

print(
    distribution.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )
)

print("\n" + "=" * 80)
print("VALIDATION MONTHLY MODEL BIAS")
print("=" * 80)

print(
    error_analysis.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )
)

print("\n" + "=" * 80)
print("PHASE 10 STEP 3 COMPLETED")
print("=" * 80)
print("Monthly target distribution:", distribution_path)
print("Overall target summary:", overall_path)
print("Monthly model bias:", error_path)
print("Manifest:", manifest_path)
print("Training and validation only: PASSED")
print("Test partition read: NO")

assert len(overall) == 2
assert len(error_analysis) > 0
assert set(error_analysis["model"]) == {
    "hist_gradient_boosting",
    "xgboost",
}

print("Temporal drift analysis validation: PASSED")
