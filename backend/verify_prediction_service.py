from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

from app.services.prediction_service import (
    engineer_pickup_time_features,
    predict_delivery,
)


def expect_value_error(label, function):
    try:
        function()
    except ValueError as exc:
        print(f"{label}: PASSED ({exc})")
        return

    raise AssertionError(f"{label}: expected ValueError, but no error occurred.")


pickup_datetime = datetime(
    2026, 12, 8, 10, 30,
    tzinfo=timezone(timedelta(hours=5, minutes=30)),
)

features = {
    "item_count": 2,
    "package_weight_kg": 2.5,
    "package_volume_cm3": 3000,
    **engineer_pickup_time_features(pickup_datetime),
    "is_weekend": 0,
    "is_cross_state": 1,
    "purchase_to_carrier_hours": 5.0,
}

print("=" * 75)
print("PHASE 15.4 — PREDICTION SERVICE VERIFICATION")
print("=" * 75)

print("\n1. Pickup-time feature formula verification")

assert math.isclose(
    features["pickup_hour_sin"],
    math.sin(2 * math.pi * 10 / 24),
    abs_tol=1e-12,
)
assert math.isclose(
    features["pickup_hour_cos"],
    math.cos(2 * math.pi * 10 / 24),
    abs_tol=1e-12,
)
assert math.isclose(
    features["pickup_day_of_week_sin"],
    math.sin(2 * math.pi * 1 / 7),
    abs_tol=1e-12,
)
assert math.isclose(
    features["pickup_day_of_week_cos"],
    math.cos(2 * math.pi * 1 / 7),
    abs_tol=1e-12,
)

print("Phase 8 cyclic feature formulas: PASSED")
print("Pickup local time:", pickup_datetime.isoformat())
print("Python weekday (Monday=0):", pickup_datetime.weekday())

print("\n2. Both serialized model prediction tests")

results = []

for dataset in ("real_olist", "synthetic_india"):
    result = predict_delivery(
        dataset=dataset,
        features=features,
        pickup_datetime=pickup_datetime,
    )

    assert result.dataset == dataset
    assert result.model_version == "1.0.0"
    assert math.isfinite(result.predicted_delivery_hours)
    assert result.predicted_delivery_hours >= 0
    assert result.lower_interval_hours >= 0
    assert result.upper_interval_hours >= result.lower_interval_hours
    assert result.interval_coverage == 0.9
    assert result.expected_delivery_datetime == (
        pickup_datetime
        + timedelta(hours=result.predicted_delivery_hours)
    )
    assert result.expected_delivery_datetime.utcoffset() == (
        pickup_datetime.utcoffset()
    )

    print(f"\nDataset: {result.dataset}")
    print("Model version:", result.model_version)
    print("Predicted hours:", round(result.predicted_delivery_hours, 4))
    print("Lower interval:", round(result.lower_interval_hours, 4))
    print("Upper interval:", round(result.upper_interval_hours, 4))
    print("Expected delivery:", result.expected_delivery_datetime.isoformat())
    print("Interval coverage:", result.interval_coverage)
    print("Interval method:", result.interval_method)
    print("Prediction scenario:", result.prediction_scenario)
    print("Prediction output and interval checks: PASSED")

    results.append({
        "dataset": result.dataset,
        "model_version": result.model_version,
        "predicted_delivery_hours": result.predicted_delivery_hours,
        "lower_interval_hours": result.lower_interval_hours,
        "upper_interval_hours": result.upper_interval_hours,
        "expected_delivery_datetime": (
            result.expected_delivery_datetime.isoformat()
        ),
        "interval_coverage": result.interval_coverage,
        "interval_method": result.interval_method,
    })


print("\n3. Documented missing-value handling")

missing_features = dict(features)
missing_features["package_weight_kg"] = None
missing_features["package_volume_cm3"] = None
missing_features["purchase_to_carrier_hours"] = None

for dataset in ("real_olist", "synthetic_india"):
    result = predict_delivery(
        dataset=dataset,
        features=missing_features,
        pickup_datetime=pickup_datetime,
    )

    assert math.isfinite(result.predicted_delivery_hours)
    assert result.predicted_delivery_hours >= 0

    print(
        f"{dataset}: prediction with three documented missing values PASSED"
    )


print("\n4. Invalid-input rejection tests")

expect_value_error(
    "Unsupported dataset",
    lambda: predict_delivery(
        "unknown_dataset", features, pickup_datetime
    ),
)

incomplete_features = dict(features)
incomplete_features.pop("item_count")

expect_value_error(
    "Missing required feature",
    lambda: predict_delivery(
        "synthetic_india", incomplete_features, pickup_datetime
    ),
)

negative_weight_features = dict(features)
negative_weight_features["package_weight_kg"] = -1

expect_value_error(
    "Negative package weight",
    lambda: predict_delivery(
        "synthetic_india", negative_weight_features, pickup_datetime
    ),
)

invalid_binary_features = dict(features)
invalid_binary_features["is_cross_state"] = 2

expect_value_error(
    "Invalid binary feature",
    lambda: predict_delivery(
        "synthetic_india", invalid_binary_features, pickup_datetime
    ),
)

infinite_features = dict(features)
infinite_features["item_count"] = float("inf")

expect_value_error(
    "Infinite required feature",
    lambda: predict_delivery(
        "synthetic_india", infinite_features, pickup_datetime
    ),
)

expect_value_error(
    "Timezone-naive pickup datetime",
    lambda: predict_delivery(
        "synthetic_india",
        features,
        datetime(2026, 12, 8, 10, 30),
    ),
)

print("\n5. Verification summary")

summary = {
    "phase": "15.4",
    "status": "passed",
    "datasets_tested": [
        "real_olist",
        "synthetic_india",
    ],
    "normal_predictions": results,
    "missing_value_tests": "passed for both datasets",
    "invalid_input_tests": "passed",
    "timezone_test": "passed",
    "database_modified": False,
    "model_bundles_modified": False,
}

summary_path = (
    Path(__file__).resolve().parent
    / "phase15_4_prediction_service_verification.json"
)

summary_path.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8",
)

print("Verification report:", summary_path)
print("\nPHASE 15.4 PREDICTION SERVICE VERIFICATION: PASSED")
