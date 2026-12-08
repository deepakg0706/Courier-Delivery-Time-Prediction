from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
PREPROCESS_DIR = ROOT / "dataset" / "processed" / "preprocessing"
FEATURE_DIR = ROOT / "dataset" / "processed" / "features"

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

CONFIGS = [
    {
        "name": "REAL OLIST",
        "source_file": PREPROCESS_DIR / "real_olist_processed.csv",
        "feature_file": FEATURE_DIR / "real_olist_features.csv",
        "id_column": "order_id",
        "source_label": "real_olist_brazil",
        "weight_missing": 16,
        "volume_missing": 16,
        "purchase_missing": 165,
    },
    {
        "name": "SYNTHETIC INDIA",
        "source_file": PREPROCESS_DIR / "synthetic_india_processed.csv",
        "feature_file": FEATURE_DIR / "synthetic_india_features.csv",
        "id_column": "shipment_id",
        "source_label": "synthetic_india",
        "weight_missing": 0,
        "volume_missing": 0,
        "purchase_missing": 0,
    },
]

EXPECTED_COLUMNS = [
    "dataset_source",
    "source_record_id",
    *FEATURES,
    TARGET,
]

def validate(config):
    print("\n" + "=" * 75)
    print(config["name"])
    print("=" * 75)

    source = pd.read_csv(config["source_file"])
    output = pd.read_csv(config["feature_file"])

    assert len(source) == len(output), "Row count mismatch"
    print("Row count: PASSED")

    assert output.columns.tolist() == EXPECTED_COLUMNS
    print("Exact output schema: PASSED")

    assert output["dataset_source"].eq(config["source_label"]).all()
    print("Dataset source label: PASSED")

    assert output["source_record_id"].equals(source[config["id_column"]])
    print("Source record IDs and row order: PASSED")

    assert output["source_record_id"].is_unique
    print("Unique record IDs: PASSED")

    assert np.allclose(
        output[TARGET].to_numpy(),
        source[TARGET].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
    print("Target preservation: PASSED")

    assert (output[TARGET] > 0).all()
    print("Positive target values: PASSED")

    assert output["item_count"].equals(source["item_count"])
    print("Item count preservation: PASSED")

    weight_source = (
        "package_weight_kg_sum"
        if config["name"] == "REAL OLIST"
        else "package_weight_kg"
    )
    volume_source = (
        "package_volume_cm3_sum"
        if config["name"] == "REAL OLIST"
        else "package_volume_cm3"
    )

    assert output["package_weight_kg"].isna().sum() == config["weight_missing"]
    assert output["package_volume_cm3"].isna().sum() == config["volume_missing"]
    print("Weight and volume missing-value preservation: PASSED")

    assert output["package_weight_kg"].isna().equals(
        source[weight_source].isna()
    )
    assert output["package_volume_cm3"].isna().equals(
        source[volume_source].isna()
    )
    print("Measurement missingness matches source: PASSED")

    assert (
        output["purchase_to_carrier_hours"].isna().sum()
        == config["purchase_missing"]
    )
    assert output["purchase_to_carrier_hours"].isna().equals(
        source["purchase_to_carrier_hours"].isna()
    )
    print("Purchase-to-carrier missingness preservation: PASSED")

    numeric = output[FEATURES].select_dtypes(include="number")

    assert not np.isinf(numeric.to_numpy(dtype=float)).any()
    print("No infinite feature values: PASSED")

    assert output[FEATURES].isna().sum().to_dict() == {
        "item_count": 0,
        "package_weight_kg": config["weight_missing"],
        "package_volume_cm3": config["volume_missing"],
        "pickup_hour_sin": 0,
        "pickup_hour_cos": 0,
        "pickup_day_of_week_sin": 0,
        "pickup_day_of_week_cos": 0,
        "is_weekend": 0,
        "is_cross_state": 0,
        "purchase_to_carrier_hours": config["purchase_missing"],
    }
    print("Feature missing-value policy: PASSED")

    for column in [
        "pickup_hour_sin",
        "pickup_hour_cos",
        "pickup_day_of_week_sin",
        "pickup_day_of_week_cos",
    ]:
        assert output[column].between(-1.0000001, 1.0000001).all()

    print("Cyclic feature ranges: PASSED")

    assert output["is_weekend"].isin([True, False]).all()
    assert output["is_cross_state"].isin([True, False]).all()
    print("Boolean feature values: PASSED")

    assert not any(
        column in FEATURES
        for column in [
            "source_record_id",
            "dataset_source",
            TARGET,
            "actual_delivery_datetime",
        ]
    )
    print("No identifier or target leakage in feature list: PASSED")

    print("Validated rows:", len(output))
    print("Validated features:", len(FEATURES))

for config in CONFIGS:
    validate(config)

manifest_path = FEATURE_DIR / "feature_engineering_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

assert manifest["prediction_scenario"] == "at_pickup_or_carrier_handover"
assert manifest["target"] == TARGET
assert manifest["feature_columns"] == FEATURES
print("\nFeature engineering manifest: PASSED")

print("\n" + "=" * 75)
print("ENGINEERED FEATURE VALIDATION PASSED.")
print("=" * 75)
