from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

INPUT_FILE = (
    PROJECT / "dataset" / "raw" / "synthetic"
    / "synthetic_courier_shipments.csv"
)

OUTPUT_DIR = PROJECT / "dataset" / "processed" / "preprocessing"
OUTPUT_FILE = OUTPUT_DIR / "synthetic_india_processed.csv"
REPORT_FILE = OUTPUT_DIR / "synthetic_preprocessing_report.txt"

EXPECTED_SOURCE = "synthetic_india"
EXPECTED_ROWS = 50000

print("=" * 75)
print("SYNTHETIC INDIA DATASET PREPROCESSING")
print("=" * 75)

# ------------------------------------------------------------
# 1. CHECK INPUT
# ------------------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file missing: {INPUT_FILE}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n[1/8] Loading original synthetic dataset...")

df = pd.read_csv(INPUT_FILE)

original_rows = len(df)
original_columns = len(df.columns)

print(f"Rows: {original_rows:,}")
print(f"Columns: {original_columns}")

if original_rows != EXPECTED_ROWS:
    raise ValueError(
        f"Expected {EXPECTED_ROWS} records, found {original_rows}"
    )

# ------------------------------------------------------------
# 2. VERIFY REQUIRED COLUMNS
# ------------------------------------------------------------

print("\n[2/8] Checking required columns...")

required_columns = [
    "shipment_id",
    "dataset_source",
    "origin_city",
    "origin_state",
    "destination_city",
    "destination_state",
    "country_code",
    "distance_km",
    "package_weight_kg",
    "package_volume_cm3",
    "item_count",
    "freight_value",
    "purchase_datetime",
    "purchase_to_carrier_hours",
    "pickup_datetime",
    "pickup_hour",
    "pickup_day_of_week",
    "is_weekend",
    "is_cross_state",
    "actual_delivery_datetime",
    "actual_delivery_hours",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if len(df.columns) != len(required_columns):
    raise ValueError(
        f"Unexpected schema size: {len(df.columns)} columns"
    )

print("Required schema: PASSED")

# ------------------------------------------------------------
# 3. PARSE TIMESTAMPS
# ------------------------------------------------------------

print("\n[3/8] Parsing timestamps...")

timestamp_columns = [
    "purchase_datetime",
    "pickup_datetime",
    "actual_delivery_datetime",
]

for column in timestamp_columns:
    df[column] = pd.to_datetime(
        df[column],
        errors="coerce"
    )

for column in timestamp_columns:
    invalid_count = int(df[column].isna().sum())

    if invalid_count:
        raise ValueError(
            f"{column} contains {invalid_count} invalid timestamps"
        )

print("Timestamp parsing: PASSED")

# ------------------------------------------------------------
# 4. VALIDATE SOURCE AND IDENTIFIERS
# ------------------------------------------------------------

print("\n[4/8] Validating identifiers and source labels...")

if df["shipment_id"].isna().any():
    raise ValueError("Missing shipment IDs detected.")

if df["shipment_id"].duplicated().any():
    raise ValueError("Duplicate shipment IDs detected.")

if not df["dataset_source"].eq(EXPECTED_SOURCE).all():
    raise ValueError("Unexpected dataset_source values.")

if not df["country_code"].eq("IN").all():
    raise ValueError("Unexpected country codes.")

if df[required_columns].isna().any().any():
    missing = df[required_columns].isna().sum()
    raise ValueError(
        f"Missing values detected:\n{missing[missing > 0]}"
    )

print("Unique shipment IDs: PASSED")
print("Dataset source: PASSED")
print("Country code: PASSED")
print("Required field completeness: PASSED")

# ------------------------------------------------------------
# 5. VALIDATE NUMERIC VALUES
# ------------------------------------------------------------

print("\n[5/8] Validating numeric fields...")

numeric_columns = [
    "distance_km",
    "package_weight_kg",
    "package_volume_cm3",
    "item_count",
    "freight_value",
    "purchase_to_carrier_hours",
    "pickup_hour",
    "pickup_day_of_week",
    "actual_delivery_hours",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    if df[column].isna().any():
        raise ValueError(
            f"Invalid numeric values in {column}"
        )

    if not np.isfinite(df[column].to_numpy(dtype=float)).all():
        raise ValueError(
            f"Non-finite numeric values in {column}"
        )

positive_columns = [
    "distance_km",
    "package_weight_kg",
    "package_volume_cm3",
    "item_count",
    "actual_delivery_hours",
]

for column in positive_columns:
    if (df[column] <= 0).any():
        raise ValueError(
            f"Non-positive values detected in {column}"
        )

if (df["freight_value"] < 0).any():
    raise ValueError("Negative freight values detected.")

if (df["purchase_to_carrier_hours"] < 0).any():
    raise ValueError("Negative purchase-to-carrier duration.")

if not df["pickup_hour"].between(0, 23).all():
    raise ValueError("Invalid pickup_hour values.")

if not df["pickup_day_of_week"].between(0, 6).all():
    raise ValueError("Invalid pickup_day_of_week values.")

print("Numeric validity: PASSED")

# ------------------------------------------------------------
# 6. VALIDATE TIMESTAMP CHRONOLOGY AND DERIVED FEATURES
# ------------------------------------------------------------

print("\n[6/8] Validating timestamp chronology and features...")

if not (
    df["purchase_datetime"] <= df["pickup_datetime"]
).all():
    raise ValueError("Purchase occurs after pickup.")

if not (
    df["pickup_datetime"] <= df["actual_delivery_datetime"]
).all():
    raise ValueError("Delivery occurs before pickup.")

calculated_delivery_hours = (
    df["actual_delivery_datetime"] - df["pickup_datetime"]
).dt.total_seconds() / 3600

target_difference = (
    df["actual_delivery_hours"] - calculated_delivery_hours
).abs()

if target_difference.max() > 1e-6:
    raise ValueError(
        "Actual delivery duration does not match timestamps. "
        f"Maximum difference: {target_difference.max()}"
    )

calculated_purchase_to_carrier = (
    df["pickup_datetime"] - df["purchase_datetime"]
).dt.total_seconds() / 3600

purchase_difference = (
    df["purchase_to_carrier_hours"] - calculated_purchase_to_carrier
).abs()

if purchase_difference.max() > 1e-5:
    raise ValueError(
        "Purchase-to-carrier duration does not match timestamps. "
        f"Maximum difference: {purchase_difference.max()}"
    )

if not (
    df["pickup_hour"].astype(int)
    == df["pickup_datetime"].dt.hour
).all():
    raise ValueError("Pickup hour consistency check failed.")

if not (
    df["pickup_day_of_week"].astype(int)
    == df["pickup_datetime"].dt.dayofweek
).all():
    raise ValueError("Pickup weekday consistency check failed.")

calculated_weekend = df["pickup_datetime"].dt.dayofweek >= 5

if not (
    df["is_weekend"].astype(bool) == calculated_weekend
).all():
    raise ValueError("Weekend indicator consistency check failed.")

calculated_cross_state = (
    df["origin_state"].astype(str).str.strip().str.casefold()
    != df["destination_state"].astype(str).str.strip().str.casefold()
)

if not (
    df["is_cross_state"].astype(bool) == calculated_cross_state
).all():
    raise ValueError("Cross-state indicator consistency check failed.")

print("Timestamp chronology: PASSED")
print("Delivery target consistency: PASSED")
print("Purchase-to-carrier consistency: PASSED")
print("Pickup hour consistency: PASSED")
print("Pickup weekday consistency: PASSED")
print("Weekend indicator consistency: PASSED")
print("Cross-state indicator consistency: PASSED")

# ------------------------------------------------------------
# 7. SAVE PROCESSED DATASET
# ------------------------------------------------------------

print("\n[7/8] Saving processed synthetic dataset...")

# Preserve original fields and their meanings.
# Datetime values are saved in a consistent ISO-compatible format.
df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)

if not OUTPUT_FILE.exists() or OUTPUT_FILE.stat().st_size == 0:
    raise FileNotFoundError("Processed synthetic CSV was not saved.")

saved_df = pd.read_csv(OUTPUT_FILE)

if len(saved_df) != original_rows:
    raise ValueError("Saved record count does not match input.")

if list(saved_df.columns) != required_columns:
    raise ValueError("Saved column order/schema changed.")

# ------------------------------------------------------------
# 8. GENERATE REPORT
# ------------------------------------------------------------

print("\n[8/8] Generating preprocessing report...")

same_state_count = int((~df["is_cross_state"].astype(bool)).sum())
cross_state_count = int(df["is_cross_state"].astype(bool).sum())

report = [
    "SYNTHETIC INDIA PREPROCESSING REPORT",
    "=" * 65,
    "",
    "SOURCE",
    "Synthetic Indian courier shipment dataset",
    f"Dataset source label: {EXPECTED_SOURCE}",
    "",
    "INPUT",
    f"Original records: {original_rows:,}",
    f"Original columns: {original_columns}",
    "",
    "VALIDATION",
    "Required schema: PASSED",
    "Unique shipment IDs: PASSED",
    "Missing required values: 0",
    "Timestamp chronology: PASSED",
    "Delivery target consistency: PASSED",
    "Purchase-to-carrier consistency: PASSED",
    "Pickup calendar features: PASSED",
    "Cross-state indicator: PASSED",
    "",
    "ROUTE DISTRIBUTION",
    f"Same-state shipments: {same_state_count:,}",
    f"Cross-state shipments: {cross_state_count:,}",
    "",
    "TARGET STATISTICS (HOURS)",
    f"Mean: {df['actual_delivery_hours'].mean():.4f}",
    f"Median: {df['actual_delivery_hours'].median():.4f}",
    f"Minimum: {df['actual_delivery_hours'].min():.4f}",
    f"Maximum: {df['actual_delivery_hours'].max():.4f}",
    "",
    "IMPORTANT LIMITATIONS",
    "- Target values are synthetically simulated.",
    "- Synthetic performance is not proof of real-world Indian courier accuracy.",
    "- Actual delivery datetime and target are audit/target fields, not predictors.",
    "- Dataset remains separate from real Olist data.",
    "- No records were intentionally discarded.",
    "",
    "OUTPUT",
    str(OUTPUT_FILE),
]

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "\n".join(report))
print("\nSYNTHETIC PREPROCESSING COMPLETED SUCCESSFULLY.")
