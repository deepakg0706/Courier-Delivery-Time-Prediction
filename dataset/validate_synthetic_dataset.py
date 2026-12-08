from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "synthetic"
    / "synthetic_courier_shipments.csv"
)

EXPECTED_ROWS = 50_000

print("===== INDEPENDENT SYNTHETIC CSV VALIDATION =====")

if not CSV_FILE.exists():
    raise FileNotFoundError(CSV_FILE)

df = pd.read_csv(CSV_FILE)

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

missing_columns = sorted(set(required_columns) - set(df.columns))
extra_columns = sorted(set(df.columns) - set(required_columns))

assert not missing_columns, f"Missing columns: {missing_columns}"
assert not extra_columns, f"Unexpected columns: {extra_columns}"
assert len(df) == EXPECTED_ROWS, "Incorrect row count."
assert df["shipment_id"].is_unique, "Duplicate shipment IDs."
assert not df.isna().any().any(), "Missing values found."
assert df["dataset_source"].eq("synthetic_india").all()
assert df["country_code"].eq("IN").all()

# Parse timestamps independently from the saved CSV.
date_columns = [
    "purchase_datetime",
    "pickup_datetime",
    "actual_delivery_datetime",
]

for column in date_columns:
    df[column] = pd.to_datetime(df[column], errors="coerce")
    assert df[column].notna().all(), f"Invalid timestamps in {column}"

# Check chronology.
assert (
    df["purchase_datetime"] < df["pickup_datetime"]
).all(), "Purchase/pickup chronology error."

assert (
    df["actual_delivery_datetime"] > df["pickup_datetime"]
).all(), "Pickup/delivery chronology error."

# Recalculate target from timestamps.
calculated_hours = (
    df["actual_delivery_datetime"] - df["pickup_datetime"]
).dt.total_seconds() / 3600

target_difference = (
    calculated_hours - df["actual_delivery_hours"]
).abs()

assert target_difference.max() < 0.00001, (
    "Target does not match timestamp difference."
)

# Validate derived calendar features.
assert (
    df["pickup_hour"] == df["pickup_datetime"].dt.hour
).all(), "Pickup hour mismatch."

assert (
    df["pickup_day_of_week"] == df["pickup_datetime"].dt.dayofweek
).all(), "Pickup weekday mismatch."

assert (
    df["is_weekend"] == (df["pickup_datetime"].dt.dayofweek >= 5)
).all(), "Weekend feature mismatch."

assert (
    df["is_cross_state"]
    == (df["origin_state"] != df["destination_state"])
).all(), "Cross-state feature mismatch."

# Validate numeric features.
numeric_columns = [
    "distance_km",
    "package_weight_kg",
    "package_volume_cm3",
    "item_count",
    "freight_value",
    "purchase_to_carrier_hours",
    "actual_delivery_hours",
]

numeric_values = df[numeric_columns].to_numpy(dtype=float)

assert np.isfinite(numeric_values).all(), "Invalid numeric values."
assert (df["distance_km"] > 0).all()
assert (df["package_weight_kg"] > 0).all()
assert (df["package_volume_cm3"] > 0).all()
assert (df["item_count"] >= 1).all()
assert (df["purchase_to_carrier_hours"] > 0).all()
assert (df["actual_delivery_hours"] > 0).all()

print("\nPASS: Required schema")
print("PASS: 50,000 records")
print("PASS: Unique shipment IDs")
print("PASS: No missing values")
print("PASS: Timestamp chronology")
print("PASS: Target matches timestamp difference")
print("PASS: Pickup calendar features")
print("PASS: Cross-state feature")
print("PASS: Numeric ranges")
print("PASS: Synthetic source labels")

print("\n===== ADDITIONAL DATASET STATISTICS =====")
print("Unique origin cities:", df["origin_city"].nunique())
print("Unique destination cities:", df["destination_city"].nunique())
print("Unique origin states:", df["origin_state"].nunique())
print("Unique destination states:", df["destination_state"].nunique())
print("Cross-state shipments:", int(df["is_cross_state"].sum()))
print("Same-state shipments:", int((~df["is_cross_state"]).sum()))
print("Targets capped at 240 hours:", int((df["actual_delivery_hours"] == 240).sum()))

print("\n===== DELIVERY DURATION QUANTILES =====")
print(
    df["actual_delivery_hours"]
    .quantile([0, 0.01, 0.25, 0.50, 0.75, 0.95, 0.99, 1])
    .round(2)
)

print("\n===== DATE RANGE =====")
print("First pickup:", df["pickup_datetime"].min())
print("Last pickup:", df["pickup_datetime"].max())

print("\n===== FILE SIZE =====")
print(f"{CSV_FILE.stat().st_size:,} bytes")

print("\n===== INDEPENDENT VALIDATION PASSED =====")
