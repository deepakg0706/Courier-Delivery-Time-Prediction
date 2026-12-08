from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)

pickup_datetime = datetime(
    2026, 12, 8, 10, 30,
    tzinfo=timezone(timedelta(hours=5, minutes=30)),
)

base_payload = {
    "dataset": "synthetic_india",
    "pickup_datetime": pickup_datetime.isoformat(),
    "features": {
        "item_count": 2,
        "package_weight_kg": 2.5,
        "package_volume_cm3": 3000,
        "pickup_hour_sin": 0.5,
        "pickup_hour_cos": -0.8660254037844386,
        "pickup_day_of_week_sin": 0.7818314824680298,
        "pickup_day_of_week_cos": 0.6234898018587336,
        "is_weekend": False,
        "is_cross_state": True,
        "purchase_to_carrier_hours": 5.0,
    },
}


def expect_422(label, payload):
    response = client.post(
        "/api/v1/predictions/estimate",
        json=payload,
    )

    assert response.status_code == 422, (
        f"{label}: expected 422, got {response.status_code}: "
        f"{response.text}"
    )

    print(f"{label}: PASSED (HTTP 422)")


print("=" * 75)
print("PHASE 15.5 — PREDICTION API VERIFICATION")
print("=" * 75)


# ------------------------------------------------------------
# 1. Root and health endpoints
# ------------------------------------------------------------

print("\n1. Existing endpoint verification")

root_response = client.get("/")
assert root_response.status_code == 200
assert root_response.json()["health"] == "/api/v1/health"
assert root_response.json()["prediction"] == (
    "/api/v1/predictions/estimate"
)
print("Root endpoint: PASSED")

health_response = client.get("/api/v1/health")
assert health_response.status_code == 200
assert health_response.json()["status"] == "healthy"
print("Health endpoint: PASSED")


# ------------------------------------------------------------
# 2. Prediction endpoint for both models
# ------------------------------------------------------------

print("\n2. Prediction endpoint tests")

prediction_results = []

for dataset in ("real_olist", "synthetic_india"):
    payload = json.loads(json.dumps(base_payload))
    payload["dataset"] = dataset

    response = client.post(
        "/api/v1/predictions/estimate",
        json=payload,
    )

    assert response.status_code == 200, (
        f"{dataset}: HTTP {response.status_code}: {response.text}"
    )

    data = response.json()

    assert data["dataset"] == dataset
    assert data["model_version"] == "1.0.0"
    assert data["predicted_delivery_hours"] >= 0
    assert data["lower_interval_hours"] >= 0
    assert data["upper_interval_hours"] >= data["lower_interval_hours"]
    assert data["interval_coverage"] == 0.9
    assert data["prediction_target"] == "actual_delivery_hours"
    assert data["prediction_scenario"] == (
        "at_pickup_or_carrier_handover"
    )
    assert data["interval_method"] == "chronological_split_conformal"
    assert isinstance(data["limitations"], list)
    assert data["expected_delivery_datetime"].endswith("+05:30")

    print(f"\nDataset: {dataset}")
    print("HTTP status:", response.status_code)
    print("Model version:", data["model_version"])
    print(
        "Predicted hours:",
        round(data["predicted_delivery_hours"], 4),
    )
    print(
        "Interval:",
        round(data["lower_interval_hours"], 4),
        "to",
        round(data["upper_interval_hours"], 4),
    )
    print("Expected delivery:", data["expected_delivery_datetime"])
    print("Nominal interval coverage:", data["interval_coverage"])
    print("Prediction API: PASSED")

    prediction_results.append({
        "dataset": dataset,
        "model_version": data["model_version"],
        "predicted_delivery_hours": data["predicted_delivery_hours"],
        "lower_interval_hours": data["lower_interval_hours"],
        "upper_interval_hours": data["upper_interval_hours"],
        "expected_delivery_datetime": data["expected_delivery_datetime"],
        "interval_coverage": data["interval_coverage"],
    })


# ------------------------------------------------------------
# 3. Optional missing feature handling
# ------------------------------------------------------------

print("\n3. Optional missing-value API test")

missing_payload = json.loads(json.dumps(base_payload))
missing_payload["features"]["package_weight_kg"] = None
missing_payload["features"]["package_volume_cm3"] = None
missing_payload["features"]["purchase_to_carrier_hours"] = None

response = client.post(
    "/api/v1/predictions/estimate",
    json=missing_payload,
)

assert response.status_code == 200, response.text
assert response.json()["predicted_delivery_hours"] >= 0

print("Three documented optional missing values: PASSED")


# ------------------------------------------------------------
# 4. Invalid request tests
# ------------------------------------------------------------

print("\n4. Invalid request rejection tests")

invalid_payload = json.loads(json.dumps(base_payload))
invalid_payload["dataset"] = "unknown_dataset"
expect_422("Unsupported dataset", invalid_payload)

invalid_payload = json.loads(json.dumps(base_payload))
del invalid_payload["features"]["item_count"]
expect_422("Missing required feature", invalid_payload)

invalid_payload = json.loads(json.dumps(base_payload))
invalid_payload["pickup_datetime"] = "2026-12-08T10:30:00"
expect_422("Timezone-naive datetime", invalid_payload)

invalid_payload = json.loads(json.dumps(base_payload))
invalid_payload["features"]["package_weight_kg"] = -5
expect_422("Negative package weight", invalid_payload)

invalid_payload = json.loads(json.dumps(base_payload))
invalid_payload["features"]["is_weekend"] = 1
expect_422("Non-boolean binary feature", invalid_payload)

invalid_payload = json.loads(json.dumps(base_payload))
invalid_payload["unexpected_field"] = "not_allowed"
expect_422("Unexpected request field", invalid_payload)

# Send Infinity as raw request content because httpx's JSON encoder
# correctly refuses to serialize non-standard JSON numeric values.
infinite_json = json.dumps(base_payload).replace(
    '"pickup_hour_sin": 0.5',
    '"pickup_hour_sin": Infinity',
)

infinite_response = client.post(
    "/api/v1/predictions/estimate",
    content=infinite_json,
    headers={"Content-Type": "application/json"},
)

assert infinite_response.status_code == 422, (
    "Infinite feature value: expected HTTP 422, got "
    f"{infinite_response.status_code}: {infinite_response.text}"
)

print("Infinite feature value: PASSED (HTTP 422)")


# ------------------------------------------------------------
# 5. OpenAPI registration
# ------------------------------------------------------------

print("\n5. OpenAPI documentation verification")

openapi_response = client.get("/openapi.json")
assert openapi_response.status_code == 200

openapi = openapi_response.json()
paths = openapi["paths"]

assert "/api/v1/health" in paths
assert "/api/v1/predictions/estimate" in paths
assert "post" in paths["/api/v1/predictions/estimate"]

operation = paths["/api/v1/predictions/estimate"]["post"]
assert operation["summary"] == "Estimate courier delivery duration"

print("Health route in OpenAPI: PASSED")
print("Prediction route in OpenAPI: PASSED")
print("POST operation documentation: PASSED")


# ------------------------------------------------------------
# 6. Save verification report
# ------------------------------------------------------------

summary = {
    "phase": "15.5",
    "status": "passed",
    "root_endpoint": "passed",
    "health_endpoint": "passed",
    "prediction_datasets": [
        "real_olist",
        "synthetic_india",
    ],
    "prediction_results": prediction_results,
    "optional_missing_values": "passed",
    "invalid_request_tests": "passed",
    "openapi_registration": "passed",
    "database_modified": False,
    "model_bundles_modified": False,
}

summary_path = (
    Path(__file__).resolve().parent
    / "phase15_5_api_verification.json"
)

summary_path.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8",
)

print("\nVerification report:", summary_path)
print("\nPHASE 15.5 PREDICTION API VERIFICATION: PASSED")
