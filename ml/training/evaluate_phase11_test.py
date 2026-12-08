from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

SPLIT_ROOT = ROOT / "ml" / "training" / "splits"
RESULT_DIR = ROOT / "ml" / "training" / "results" / "phase11"
ARTIFACT_ROOT = ROOT / "ml" / "artifacts"

SELECTION_PATH = (
    ROOT
    / "ml"
    / "training"
    / "results"
    / "phase10"
    / "phase10_model_selection_manifest.json"
)

FEATURES = [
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

TARGET = "actual_delivery_hours"

DATASETS = {
    "real_olist": {
        "expected_records": 14466,
        "edges": [0, 24, 72, 168, 336, 720, np.inf],
        "labels": [
            "0-24h",
            "24-72h",
            "72-168h",
            "168-336h",
            "336-720h",
            "720h+",
        ],
    },
    "synthetic_india": {
        "expected_records": 7500,
        "edges": [0, 12, 24, 48, 72, 120, np.inf],
        "labels": [
            "0-12h",
            "12-24h",
            "24-48h",
            "48-72h",
            "72-120h",
            "120h+",
        ],
    },
}

RESULT_DIR.mkdir(parents=True, exist_ok=True)

if not SELECTION_PATH.exists():
    raise FileNotFoundError(
        f"Model-selection manifest missing: {SELECTION_PATH}"
    )

selection_manifest = json.loads(
    SELECTION_PATH.read_text(encoding="utf-8")
)

if selection_manifest.get("test_partitions_used") is not False:
    raise RuntimeError(
        "Selection manifest does not confirm untouched test partitions."
    )

selected_models = selection_manifest["selected_models"]

if set(selected_models) != set(DATASETS):
    raise AssertionError("Selected dataset list does not match expected datasets.")

all_metrics = []
all_monthly = []
all_ranges = []
evaluation_manifest = {
    "phase": 11,
    "step": 1,
    "status": "completed",
    "evaluation_type": "independent_chronological_test",
    "models_selected_before_test_evaluation": True,
    "test_partitions_used_for_model_selection": False,
    "models_retrained": False,
    "test_records": {},
    "limitations": [
        (
            "Olist represents Brazilian carrier-handover-to-customer "
            "delivery, not Indian courier operations."
        ),
        (
            "Synthetic India is simulated data and is not empirical "
            "evidence of real Indian courier performance."
        ),
        (
            "Test results are a final evaluation and must not be used "
            "to tune these same models."
        ),
    ],
}

for dataset, config in DATASETS.items():
    print("\n" + "=" * 85)
    print("INDEPENDENT TEST EVALUATION:", dataset.upper())
    print("=" * 85)

    selected = selected_models[dataset]
    artifact_path = ROOT / selected["artifact"]

    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Selected artifact not found: {artifact_path}"
        )

    test_path = SPLIT_ROOT / dataset / "test.csv"

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test partition missing: {test_path}"
        )

    # Load the test partition once for this dataset.
    test = pd.read_csv(test_path)

    if len(test) != config["expected_records"]:
        raise AssertionError(
            f"{dataset}: unexpected test record count {len(test)}"
        )

    required_columns = (
        FEATURES
        + [
            TARGET,
            "dataset_source",
            "source_record_id",
            "split_timestamp",
        ]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in test.columns
    ]

    if missing_columns:
        raise AssertionError(
            f"{dataset}: missing columns {missing_columns}"
        )

    if test["source_record_id"].duplicated().any():
        raise AssertionError(
            f"{dataset}: duplicate test record identifiers"
        )

    if not np.isfinite(
        test[TARGET].to_numpy(dtype=float)
    ).all():
        raise AssertionError(
            f"{dataset}: non-finite target values"
        )

    if (test[TARGET] <= 0).any():
        raise AssertionError(
            f"{dataset}: non-positive target values"
        )

    # Load the selected model and predict once.
    model = joblib.load(artifact_path)

    predictions = np.asarray(
        model.predict(test[FEATURES]),
        dtype=float,
    )

    actual = test[TARGET].to_numpy(dtype=float)

    if len(predictions) != len(actual):
        raise AssertionError(
            f"{dataset}: prediction count mismatch"
        )

    if not np.isfinite(predictions).all():
        raise AssertionError(
            f"{dataset}: non-finite predictions"
        )

    signed_errors = predictions - actual
    absolute_errors = np.abs(signed_errors)

    test_timestamps = pd.to_datetime(
        test["split_timestamp"],
        errors="raise",
    )

    metrics = {
        "dataset": dataset,
        "model": selected["model"],
        "target_transformation": selected["target_transformation"],
        "records": len(test),
        "mae_hours": float(mean_absolute_error(actual, predictions)),
        "rmse_hours": float(
            np.sqrt(mean_squared_error(actual, predictions))
        ),
        "median_absolute_error_hours": float(
            median_absolute_error(actual, predictions)
        ),
        "r2": float(r2_score(actual, predictions)),
        "p90_absolute_error_hours": float(
            np.quantile(absolute_errors, 0.90)
        ),
        "p95_absolute_error_hours": float(
            np.quantile(absolute_errors, 0.95)
        ),
        "mean_signed_error_hours": float(signed_errors.mean()),
        "negative_prediction_count": int(
            (predictions < 0).sum()
        ),
        "actual_mean_hours": float(actual.mean()),
        "actual_median_hours": float(np.median(actual)),
        "predicted_mean_hours": float(predictions.mean()),
        "predicted_median_hours": float(np.median(predictions)),
        "test_start": str(test_timestamps.min()),
        "test_end": str(test_timestamps.max()),
    }

    all_metrics.append(metrics)

    # Save one prediction per test record.
    prediction_frame = pd.DataFrame({
        "dataset": dataset,
        "model": selected["model"],
        "source_record_id": test["source_record_id"].astype(str),
        "split_timestamp": test_timestamps,
        "actual_hours": actual,
        "predicted_hours": predictions,
        "signed_error_hours": signed_errors,
        "absolute_error_hours": absolute_errors,
    })

    prediction_frame["calendar_month"] = (
        prediction_frame["split_timestamp"]
        .dt.to_period("M")
        .astype(str)
    )

    prediction_frame["actual_duration_range"] = pd.cut(
        actual,
        bins=config["edges"],
        labels=config["labels"],
        right=False,
        include_lowest=True,
    ).astype(str)

    prediction_path = (
        RESULT_DIR / f"{dataset}_test_predictions.csv"
    )

    prediction_frame.to_csv(
        prediction_path,
        index=False,
    )

    # Monthly test error analysis.
    for month, group in prediction_frame.groupby("calendar_month"):
        errors = group["signed_error_hours"].to_numpy()

        all_monthly.append({
            "dataset": dataset,
            "calendar_month": month,
            "records": len(group),
            "mae_hours": float(
                group["absolute_error_hours"].mean()
            ),
            "rmse_hours": float(
                np.sqrt(np.mean(errors ** 2))
            ),
            "mean_signed_error_hours": float(errors.mean()),
        })

    # Error analysis by actual delivery-duration range.
    for duration_range, group in prediction_frame.groupby(
        "actual_duration_range",
        observed=False,
    ):
        if len(group) == 0:
            continue

        errors = group["signed_error_hours"].to_numpy()
        absolute = np.abs(errors)

        all_ranges.append({
            "dataset": dataset,
            "actual_duration_range": str(duration_range),
            "records": len(group),
            "actual_mean_hours": float(
                group["actual_hours"].mean()
            ),
            "predicted_mean_hours": float(
                group["predicted_hours"].mean()
            ),
            "mae_hours": float(absolute.mean()),
            "rmse_hours": float(
                np.sqrt(np.mean(errors ** 2))
            ),
            "mean_signed_error_hours": float(errors.mean()),
            "p90_absolute_error_hours": float(
                np.quantile(absolute, 0.90)
            ),
        })

    evaluation_manifest["test_records"][dataset] = {
        "records": len(test),
        "artifact": selected["artifact"],
        "prediction_file": str(
            prediction_path.relative_to(ROOT)
        ),
        "test_start": metrics["test_start"],
        "test_end": metrics["test_end"],
    }

    del model

    print("Selected model:", selected["model"])
    print("Transformation:", selected["target_transformation"])
    print("Test records:", len(test))
    print(f"MAE: {metrics['mae_hours']:.4f} hours")
    print(f"RMSE: {metrics['rmse_hours']:.4f} hours")
    print(
        "Median AE:",
        f"{metrics['median_absolute_error_hours']:.4f} hours",
    )
    print(f"R2: {metrics['r2']:.5f}")
    print(
        "P90 absolute error:",
        f"{metrics['p90_absolute_error_hours']:.4f} hours",
    )
    print(
        "Mean signed error:",
        f"{metrics['mean_signed_error_hours']:.4f} hours",
    )
    print("Negative predictions:", metrics["negative_prediction_count"])
    print("Prediction file:", prediction_path)

metrics_df = pd.DataFrame(all_metrics)
monthly_df = pd.DataFrame(all_monthly)
ranges_df = pd.DataFrame(all_ranges)

metrics_path = RESULT_DIR / "test_model_metrics.csv"
monthly_path = RESULT_DIR / "test_monthly_errors.csv"
ranges_path = RESULT_DIR / "test_target_range_errors.csv"

metrics_df.to_csv(metrics_path, index=False)
monthly_df.to_csv(monthly_path, index=False)
ranges_df.to_csv(ranges_path, index=False)

assert len(metrics_df) == 2
assert len(monthly_df) > 0
assert len(ranges_df) > 0

for dataset, config in DATASETS.items():
    row = metrics_df[metrics_df["dataset"] == dataset]

    assert len(row) == 1
    assert int(row.iloc[0]["records"]) == config["expected_records"]

evaluation_manifest["summary_metrics_file"] = str(
    metrics_path.relative_to(ROOT)
)
evaluation_manifest["monthly_errors_file"] = str(
    monthly_path.relative_to(ROOT)
)
evaluation_manifest["target_range_errors_file"] = str(
    ranges_path.relative_to(ROOT)
)

manifest_path = RESULT_DIR / "phase11_test_evaluation_manifest.json"

manifest_path.write_text(
    json.dumps(evaluation_manifest, indent=4),
    encoding="utf-8",
)

print("\n" + "=" * 85)
print("FINAL INDEPENDENT TEST METRICS")
print("=" * 85)

print(
    metrics_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

print("\nMONTHLY TEST ERRORS")
print(
    monthly_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )
)

print("\nTEST ERRORS BY ACTUAL DELIVERY DURATION")
print(
    ranges_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.3f}",
    )
)

print("\n" + "=" * 85)
print("PHASE 11 STEP 1 COMPLETED")
print("=" * 85)
print("Test datasets evaluated:", len(metrics_df))
print("Total test predictions:", int(metrics_df["records"].sum()))
print("Metrics:", metrics_path)
print("Monthly analysis:", monthly_path)
print("Target-range analysis:", ranges_path)
print("Manifest:", manifest_path)
print("Selected models retrained: NO")
print("Test-based model tuning: NO")
print("Evaluation verification: PASSED")
