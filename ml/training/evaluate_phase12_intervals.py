from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

SPLIT_ROOT = ROOT / "ml" / "training" / "splits"
ARTIFACT_ROOT = ROOT / "ml" / "artifacts" / "phase12_calibrated"
RESULT_ROOT = ROOT / "ml" / "training" / "results" / "phase12"

manifest_path = RESULT_ROOT / "phase12_calibration_manifest.json"

FEATURE_COLUMNS = [
    "item_count",
    "package_weight_kg",
    "package_volume_cm3",
    "pickup_hour_sin",
    "pickup_hour_cos",
    "pickup_day_of_week_sin",
    "pickup_day_of_week_cos",
    "is_weekend",
    "is_cross_state",
    "purchase_to_carrier_hours",
]

DATASETS = ["real_olist", "synthetic_india"]

if not manifest_path.exists():
    raise FileNotFoundError(manifest_path)

manifest = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

overall_results = {}
monthly_rows = []
duration_rows = []
prediction_files = []

def duration_group(value):
    if value < 24:
        return "0-24h"
    if value < 72:
        return "24-72h"
    if value < 168:
        return "72-168h"
    if value < 336:
        return "168-336h"
    if value < 720:
        return "336-720h"
    return "720h+"

for dataset in DATASETS:
    print("\n" + "=" * 85)
    print("VALIDATING CALIBRATED INTERVALS:", dataset.upper())
    print("=" * 85)

    validation_path = SPLIT_ROOT / dataset / "validation.csv"
    model_path = (
        ARTIFACT_ROOT / dataset / "calibration_model.joblib"
    )

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if dataset not in manifest["models"]:
        raise AssertionError(
            f"{dataset}: calibration manifest entry missing"
        )

    info = manifest["models"][dataset]
    quantile = float(
        info["absolute_error_quantile_hours"]
    )

    validation = pd.read_csv(validation_path)

    required = FEATURE_COLUMNS + [
        "source_record_id",
        "actual_delivery_hours",
        "split_timestamp",
    ]

    missing = sorted(set(required) - set(validation.columns))

    if missing:
        raise AssertionError(
            f"{dataset}: missing validation columns: {missing}"
        )

    if validation["source_record_id"].duplicated().any():
        raise AssertionError(
            f"{dataset}: duplicate validation IDs"
        )

    X = validation[FEATURE_COLUMNS]
    actual = validation["actual_delivery_hours"].to_numpy(
        dtype=float
    )

    if not np.isfinite(actual).all() or (actual <= 0).any():
        raise AssertionError(
            f"{dataset}: invalid validation targets"
        )

    print("Loading separate calibration model...")
    model = joblib.load(model_path)

    predicted = np.asarray(
        model.predict(X),
        dtype=float,
    )

    if not np.isfinite(predicted).all():
        raise AssertionError(
            f"{dataset}: non-finite predictions"
        )

    # Symmetric split-conformal interval.
    # Delivery duration cannot be negative, so clamp only the lower bound.
    lower = np.maximum(0.0, predicted - quantile)
    upper = predicted + quantile

    covered = (actual >= lower) & (actual <= upper)
    widths = upper - lower
    absolute_errors = np.abs(predicted - actual)

    coverage = float(np.mean(covered))
    mean_width = float(np.mean(widths))
    median_width = float(np.median(widths))

    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    r2 = float(r2_score(actual, predicted))

    timestamps = pd.to_datetime(
        validation["split_timestamp"],
        errors="raise",
    )

    prediction_frame = pd.DataFrame({
        "dataset": dataset,
        "source_record_id": validation[
            "source_record_id"
        ].to_numpy(),
        "split_timestamp": timestamps.astype(str),
        "actual_hours": actual,
        "predicted_hours": predicted,
        "lower_90_hours": lower,
        "upper_90_hours": upper,
        "interval_width_hours": widths,
        "absolute_error_hours": absolute_errors,
        "covered_by_interval": covered,
    })

    prediction_path = (
        RESULT_ROOT / f"{dataset}_validation_intervals.csv"
    )

    prediction_frame.to_csv(
        prediction_path,
        index=False,
    )

    prediction_files.append(prediction_path)

    # Monthly coverage analysis.
    prediction_frame["month"] = timestamps.dt.to_period(
        "M"
    ).astype(str)

    for month, group in prediction_frame.groupby("month"):
        monthly_rows.append({
            "dataset": dataset,
            "month": month,
            "records": int(len(group)),
            "coverage": float(
                group["covered_by_interval"].mean()
            ),
            "mean_interval_width_hours": float(
                group["interval_width_hours"].mean()
            ),
            "median_interval_width_hours": float(
                group["interval_width_hours"].median()
            ),
            "mae_hours": float(
                group["absolute_error_hours"].mean()
            ),
        })

    # Coverage by actual delivery duration.
    prediction_frame["duration_group"] = (
        prediction_frame["actual_hours"].apply(duration_group)
    )

    ordered_groups = [
        "0-24h",
        "24-72h",
        "72-168h",
        "168-336h",
        "336-720h",
        "720h+",
    ]

    for group_name in ordered_groups:
        group = prediction_frame[
            prediction_frame["duration_group"] == group_name
        ]

        if len(group) == 0:
            continue

        duration_rows.append({
            "dataset": dataset,
            "duration_group": group_name,
            "records": int(len(group)),
            "coverage": float(
                group["covered_by_interval"].mean()
            ),
            "mean_interval_width_hours": float(
                group["interval_width_hours"].mean()
            ),
            "mean_absolute_error_hours": float(
                group["absolute_error_hours"].mean()
            ),
        })

    overall_results[dataset] = {
        "calibration_records": int(
            info["calibration_records"]
        ),
        "calibration_quantile_hours": quantile,
        "validation_records": int(len(validation)),
        "validation_coverage": coverage,
        "target_coverage": 0.90,
        "coverage_difference_percentage_points": (
            coverage - 0.90
        ) * 100,
        "mean_interval_width_hours": mean_width,
        "median_interval_width_hours": median_width,
        "mean_lower_bound_hours": float(np.mean(lower)),
        "mean_upper_bound_hours": float(np.mean(upper)),
        "point_prediction_mae_hours": mae,
        "point_prediction_rmse_hours": rmse,
        "point_prediction_r2": r2,
        "negative_prediction_count": int(
            np.sum(predicted < 0)
        ),
        "negative_lower_bound_count": int(
            np.sum(lower < 0)
        ),
        "prediction_file": str(
            prediction_path.relative_to(ROOT)
        ),
    }

    print("Validation records:", len(validation))
    print("Calibration quantile:", f"{quantile:.4f} hours")
    print("Empirical interval coverage:", f"{coverage:.4%}")
    print("Target coverage:", "90.00%")
    print("Mean interval width:", f"{mean_width:.4f} hours")
    print("Median interval width:", f"{median_width:.4f} hours")
    print("Point prediction MAE:", f"{mae:.4f} hours")
    print("Point prediction RMSE:", f"{rmse:.4f} hours")
    print("Point prediction R2:", f"{r2:.4f}")

monthly_frame = pd.DataFrame(monthly_rows)
duration_frame = pd.DataFrame(duration_rows)

monthly_path = RESULT_ROOT / "phase12_monthly_interval_coverage.csv"
duration_path = RESULT_ROOT / "phase12_duration_interval_coverage.csv"
summary_path = RESULT_ROOT / "phase12_interval_evaluation.json"

monthly_frame.to_csv(monthly_path, index=False)
duration_frame.to_csv(duration_path, index=False)

summary = {
    "phase": 12,
    "step": 4,
    "method": "chronological_split_conformal_prediction",
    "target_coverage": 0.90,
    "validation_used_for_interval_diagnostics": True,
    "validation_used_for_calibration": False,
    "test_data_accessed": False,
    "models_retrained_after_calibration": False,
    "datasets": overall_results,
    "monthly_coverage_file": str(monthly_path.relative_to(ROOT)),
    "duration_coverage_file": str(duration_path.relative_to(ROOT)),
    "validation_interval_files": [
        str(path.relative_to(ROOT))
        for path in prediction_files
    ],
}

summary_path.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8",
)

# Verify saved prediction files and their interval arithmetic.
for path in prediction_files:
    saved = pd.read_csv(path)

    assert len(saved) > 0
    assert saved["source_record_id"].is_unique
    assert np.isfinite(
        saved[
            [
                "actual_hours",
                "predicted_hours",
                "lower_90_hours",
                "upper_90_hours",
                "interval_width_hours",
            ]
        ].to_numpy(dtype=float)
    ).all()

    assert (saved["lower_90_hours"] >= 0).all()
    assert (
        saved["upper_90_hours"] >= saved["lower_90_hours"]
    ).all()

    assert np.allclose(
        saved["interval_width_hours"],
        saved["upper_90_hours"] - saved["lower_90_hours"],
    )

print("\n" + "=" * 85)
print("PHASE 12 STEP 4 COMPLETED")
print("=" * 85)

for dataset, result in overall_results.items():
    print(
        f"{dataset}: coverage={result['validation_coverage']:.4%}, "
        f"mean width={result['mean_interval_width_hours']:.2f}h"
    )

print("Monthly coverage report:", monthly_path)
print("Duration coverage report:", duration_path)
print("Interval evaluation summary:", summary_path)
print("Validation interval prediction files: 2")
print("Independent test data accessed: NO")
print("Calibration quantiles changed: NO")
print("PHASE 12 INTERVAL EVALUATION COMPLETED")
