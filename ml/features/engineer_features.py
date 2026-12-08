from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
INPUT_DIR = ROOT / "dataset" / "processed" / "preprocessing"
OUTPUT_DIR = ROOT / "dataset" / "processed" / "features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

TARGET_COLUMN = "actual_delivery_hours"

DATASETS = [
    {
        "name": "real_olist",
        "input": INPUT_DIR / "real_olist_processed.csv",
        "output": OUTPUT_DIR / "real_olist_features.csv",
        "id_column": "order_id",
        "weight_column": "package_weight_kg_sum",
        "volume_column": "package_volume_cm3_sum",
        "expected_source": "real_olist_brazil",
    },
    {
        "name": "synthetic_india",
        "input": INPUT_DIR / "synthetic_india_processed.csv",
        "output": OUTPUT_DIR / "synthetic_india_features.csv",
        "id_column": "shipment_id",
        "weight_column": "package_weight_kg",
        "volume_column": "package_volume_cm3",
        "expected_source": "synthetic_india",
    },
]

def engineer_dataset(config):
    print("\n" + "=" * 75)
    print("ENGINEERING:", config["name"].upper())
    print("=" * 75)

    if not config["input"].exists():
        raise FileNotFoundError(config["input"])

    df = pd.read_csv(config["input"])

    required = [
        config["id_column"],
        "dataset_source",
        "item_count",
        config["weight_column"],
        config["volume_column"],
        "pickup_hour",
        "pickup_day_of_week",
        "is_weekend",
        "is_cross_state",
        "purchase_to_carrier_hours",
        TARGET_COLUMN,
    ]

    missing_columns = sorted(set(required) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing input columns: {missing_columns}")

    if not df["dataset_source"].eq(config["expected_source"]).all():
        raise ValueError("Unexpected dataset_source value.")

    result = pd.DataFrame()

    result["dataset_source"] = df["dataset_source"]
    result["source_record_id"] = df[config["id_column"]]

    result["item_count"] = pd.to_numeric(
        df["item_count"], errors="raise"
    )

    result["package_weight_kg"] = pd.to_numeric(
        df[config["weight_column"]], errors="raise"
    )

    result["package_volume_cm3"] = pd.to_numeric(
        df[config["volume_column"]], errors="raise"
    )

    pickup_hour = pd.to_numeric(
        df["pickup_hour"], errors="raise"
    )

    weekday = pd.to_numeric(
        df["pickup_day_of_week"], errors="raise"
    )

    if not pickup_hour.between(0, 23).all():
        raise ValueError("Pickup hour outside 0-23.")

    if not weekday.between(0, 6).all():
        raise ValueError("Weekday outside 0-6.")

    result["pickup_hour_sin"] = np.sin(
        2 * np.pi * pickup_hour / 24
    )
    result["pickup_hour_cos"] = np.cos(
        2 * np.pi * pickup_hour / 24
    )

    result["pickup_day_of_week_sin"] = np.sin(
        2 * np.pi * weekday / 7
    )
    result["pickup_day_of_week_cos"] = np.cos(
        2 * np.pi * weekday / 7
    )

    result["is_weekend"] = df["is_weekend"].astype(bool)
    result["is_cross_state"] = df["is_cross_state"].astype(bool)

    result["purchase_to_carrier_hours"] = pd.to_numeric(
        df["purchase_to_carrier_hours"], errors="raise"
    )

    result[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN], errors="raise"
    )

    # Preserve missing measurement/anomaly values.
    # Imputation will happen later, after the train/test split.
    if result["item_count"].isna().any():
        raise ValueError("item_count contains missing values.")

    if (result["item_count"] <= 0).any():
        raise ValueError("item_count must be positive.")

    if (result["package_weight_kg"].dropna() < 0).any():
        raise ValueError("Negative package weight detected.")

    if (result["package_volume_cm3"].dropna() <= 0).any():
        raise ValueError("Non-positive package volume detected.")

    if (result[TARGET_COLUMN] <= 0).any():
        raise ValueError("Target must be positive.")

    # Exact shared feature order, followed by target and traceability.
    result = result[
        [
            "dataset_source",
            "source_record_id",
            *FEATURE_COLUMNS,
            TARGET_COLUMN,
        ]
    ]

    if result[FEATURE_COLUMNS].select_dtypes(
        include="object"
    ).shape[1] != 0:
        raise ValueError("Unexpected text feature detected.")

    numeric_features = result[FEATURE_COLUMNS].select_dtypes(
        include="number"
    )

    # Missing values are intentionally preserved in these columns.
    allowed_missing = {
        "package_weight_kg",
        "package_volume_cm3",
        "purchase_to_carrier_hours",
    }

    unexpected_missing = [
        column
        for column in FEATURE_COLUMNS
        if column not in allowed_missing
        and result[column].isna().any()
    ]

    if unexpected_missing:
        raise ValueError(
            f"Unexpected missing feature values: {unexpected_missing}"
        )

    # NaN is allowed for the three documented columns.
    # Positive and negative infinity are never allowed.
    if np.isinf(numeric_features.to_numpy(dtype=float)).any():
        raise ValueError("Infinite numeric feature value detected.")

    if result["source_record_id"].duplicated().any():
        raise ValueError("Duplicate source record IDs detected.")

    result.to_csv(config["output"], index=False, encoding="utf-8")

    # Read the saved file back to verify the actual output.
    saved = pd.read_csv(config["output"])

    if len(saved) != len(df):
        raise ValueError("Saved row count does not match input.")

    if saved.columns.tolist() != result.columns.tolist():
        raise ValueError("Saved output schema mismatch.")

    if saved["source_record_id"].duplicated().any():
        raise ValueError("Duplicate IDs found in saved output.")

    print("Input rows:", len(df))
    print("Output rows:", len(saved))
    print("Feature count:", len(FEATURE_COLUMNS))
    print("Missing weight:", int(saved["package_weight_kg"].isna().sum()))
    print("Missing volume:", int(saved["package_volume_cm3"].isna().sum()))
    print(
        "Missing purchase-to-carrier:",
        int(saved["purchase_to_carrier_hours"].isna().sum())
    )
    print("Target mean:", round(saved[TARGET_COLUMN].mean(), 6))
    print("Output:", config["output"])

    return {
        "dataset": config["name"],
        "rows": len(saved),
        "feature_count": len(FEATURE_COLUMNS),
        "missing_weight": int(saved["package_weight_kg"].isna().sum()),
        "missing_volume": int(saved["package_volume_cm3"].isna().sum()),
        "missing_purchase_to_carrier": int(
            saved["purchase_to_carrier_hours"].isna().sum()
        ),
        "output": str(config["output"]),
    }

reports = []

for config in DATASETS:
    reports.append(engineer_dataset(config))

manifest = {
    "prediction_scenario": "at_pickup_or_carrier_handover",
    "target": TARGET_COLUMN,
    "feature_columns": FEATURE_COLUMNS,
    "excluded_from_predictors": [
        "dataset_source",
        "source_record_id",
        TARGET_COLUMN,
        "actual_delivery_datetime",
        "purchase_datetime",
        "pickup_datetime",
        "freight_value",
        "distance_km",
        "seller_count",
    ],
    "imputation_policy": (
        "No imputation during feature engineering. "
        "Fit imputation only on training data later."
    ),
    "datasets": reports,
}

manifest_path = OUTPUT_DIR / "feature_engineering_manifest.json"
manifest_path.write_text(
    json.dumps(manifest, indent=4),
    encoding="utf-8",
)

print("\n" + "=" * 75)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 75)
print("Shared features:", len(FEATURE_COLUMNS))
print("Datasets processed:", len(reports))
print("Manifest:", manifest_path)
