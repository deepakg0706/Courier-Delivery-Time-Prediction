from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
DATA_DIR = PROJECT / "dataset" / "processed" / "preprocessing"
DOC_DIR = PROJECT / "documentation"

REAL_FILE = DATA_DIR / "real_olist_processed.csv"
SYNTHETIC_FILE = DATA_DIR / "synthetic_india_processed.csv"

REAL_RAW_ORDERS = (
    PROJECT / "dataset" / "raw" / "real"
    / "olist_brazilian_ecommerce"
    / "olist_orders_dataset.csv"
)

REPORT_FILE = DATA_DIR / "combined_preprocessing_validation_report.txt"
FEATURE_FILE = DATA_DIR / "comparable_feature_inventory.csv"

print("=" * 75)
print("COMBINED PREPROCESSING VALIDATION")
print("=" * 75)

# ------------------------------------------------------------
# 1. LOAD BOTH PROCESSED DATASETS
# ------------------------------------------------------------

for path in [REAL_FILE, SYNTHETIC_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset missing: {path}")

print("\n[1/6] Loading processed datasets...")

real = pd.read_csv(REAL_FILE)
synthetic = pd.read_csv(SYNTHETIC_FILE)

if not REAL_RAW_ORDERS.exists():
    raise FileNotFoundError(
        f"Original Olist orders file missing: {REAL_RAW_ORDERS}"
    )

raw_orders = pd.read_csv(
    REAL_RAW_ORDERS,
    usecols=[
        "order_id",
        "order_purchase_timestamp",
        "order_delivered_carrier_date",
    ],
)

raw_orders["order_purchase_timestamp"] = pd.to_datetime(
    raw_orders["order_purchase_timestamp"],
    errors="coerce",
)

raw_orders["order_delivered_carrier_date"] = pd.to_datetime(
    raw_orders["order_delivered_carrier_date"],
    errors="coerce",
)

raw_orders["source_purchase_to_carrier_hours"] = (
    raw_orders["order_delivered_carrier_date"]
    - raw_orders["order_purchase_timestamp"]
).dt.total_seconds() / 3600

processed_order_ids = set(real["order_id"].dropna())

raw_processed_orders = raw_orders[
    raw_orders["order_id"].isin(processed_order_ids)
]

expected_negative_feature_count = int(
    (
        raw_processed_orders["source_purchase_to_carrier_hours"] < 0
    ).sum()
)

print(f"Source-confirmed negative feature anomalies: {expected_negative_feature_count:,}")

print(f"Real Olist records: {len(real):,}")
print(f"Synthetic India records: {len(synthetic):,}")

if len(real) != 96437:
    raise ValueError(f"Unexpected Olist row count: {len(real)}")

if len(synthetic) != 50000:
    raise ValueError(f"Unexpected synthetic row count: {len(synthetic)}")

# ------------------------------------------------------------
# 2. VALIDATE REAL OLIST OUTPUT
# ------------------------------------------------------------

print("\n[2/6] Validating real Olist output...")

real_required = [
    "dataset_source",
    "order_id",
    "origin_city",
    "origin_state",
    "destination_city",
    "destination_state",
    "is_cross_state",
    "item_count",
    "seller_count",
    "package_weight_kg_sum",
    "package_volume_cm3_sum",
    "purchase_datetime",
    "carrier_handover_datetime",
    "pickup_hour",
    "pickup_day_of_week",
    "is_weekend",
    "purchase_to_carrier_hours",
    "actual_delivery_datetime",
    "actual_delivery_hours",
]

missing = sorted(set(real_required) - set(real.columns))
if missing:
    raise ValueError(f"Olist required columns missing: {missing}")

if real["order_id"].isna().any() or real["order_id"].duplicated().any():
    raise ValueError("Olist order IDs are missing or duplicated.")

if not real["dataset_source"].eq("real_olist_brazil").all():
    raise ValueError("Olist source label validation failed.")

real_dates = [
    "purchase_datetime",
    "carrier_handover_datetime",
    "actual_delivery_datetime",
]

for column in real_dates:
    real[column] = pd.to_datetime(real[column], errors="coerce")
    if real[column].isna().any():
        raise ValueError(f"Olist invalid timestamp: {column}")

real_target = (
    real["actual_delivery_datetime"]
    - real["carrier_handover_datetime"]
).dt.total_seconds() / 3600

if not np.allclose(
    real["actual_delivery_hours"],
    real_target,
    rtol=0,
    atol=1e-6,
):
    raise ValueError("Olist target timestamp validation failed.")

if (real["actual_delivery_hours"] <= 0).any():
    raise ValueError("Olist contains non-positive targets.")

real_purchase_to_carrier = real["purchase_to_carrier_hours"]

if (real_purchase_to_carrier.dropna() < 0).any():
    raise ValueError(
        "Olist contains negative non-missing purchase-to-carrier features."
    )

real_missing_purchase_to_carrier = int(
    real_purchase_to_carrier.isna().sum()
)

if real_missing_purchase_to_carrier != expected_negative_feature_count:
    raise ValueError(
        "Olist purchase-to-carrier missing count does not match "
        "source-confirmed negative anomalies. "
        f"Expected {expected_negative_feature_count}, "
        f"found {real_missing_purchase_to_carrier}."
    )

if not (
    real["pickup_hour"].astype(int)
    == real["carrier_handover_datetime"].dt.hour
).all():
    raise ValueError("Olist pickup-hour consistency failed.")

if not (
    real["pickup_day_of_week"].astype(int)
    == real["carrier_handover_datetime"].dt.dayofweek
).all():
    raise ValueError("Olist pickup weekday consistency failed.")

if not (
    real["is_weekend"].astype(bool)
    == (real["carrier_handover_datetime"].dt.dayofweek >= 5)
).all():
    raise ValueError("Olist weekend consistency failed.")

real_cross_state = (
    real["origin_state"].astype(str).str.casefold()
    != real["destination_state"].astype(str).str.casefold()
)

if not (
    real["is_cross_state"].astype(bool) == real_cross_state
).all():
    raise ValueError("Olist cross-state consistency failed.")

print("Olist row count: PASSED")
print("Olist identifiers and source: PASSED")
print("Olist timestamps and target: PASSED")
print("Olist purchase-to-carrier anomaly handling: PASSED")
print("Olist pickup calendar features: PASSED")
print("Olist cross-state indicator: PASSED")

# ------------------------------------------------------------
# 3. VALIDATE SYNTHETIC OUTPUT
# ------------------------------------------------------------

print("\n[3/6] Validating synthetic India output...")

synthetic_required = [
    "shipment_id",
    "dataset_source",
    "distance_km",
    "package_weight_kg",
    "package_volume_cm3",
    "item_count",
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

missing = sorted(set(synthetic_required) - set(synthetic.columns))
if missing:
    raise ValueError(f"Synthetic required columns missing: {missing}")

if (
    synthetic["shipment_id"].isna().any()
    or synthetic["shipment_id"].duplicated().any()
):
    raise ValueError("Synthetic shipment IDs are missing or duplicated.")

if not synthetic["dataset_source"].eq("synthetic_india").all():
    raise ValueError("Synthetic source label validation failed.")

synthetic_dates = [
    "purchase_datetime",
    "pickup_datetime",
    "actual_delivery_datetime",
]

for column in synthetic_dates:
    synthetic[column] = pd.to_datetime(
        synthetic[column],
        errors="coerce"
    )
    if synthetic[column].isna().any():
        raise ValueError(f"Synthetic invalid timestamp: {column}")

synthetic_target = (
    synthetic["actual_delivery_datetime"]
    - synthetic["pickup_datetime"]
).dt.total_seconds() / 3600

if not np.allclose(
    synthetic["actual_delivery_hours"],
    synthetic_target,
    rtol=0,
    atol=1e-6,
):
    raise ValueError("Synthetic target timestamp validation failed.")

if (synthetic["actual_delivery_hours"] <= 0).any():
    raise ValueError("Synthetic contains non-positive targets.")

if (synthetic["purchase_to_carrier_hours"] < 0).any():
    raise ValueError("Synthetic contains negative purchase-to-carrier durations.")

if not (
    synthetic["pickup_hour"].astype(int)
    == synthetic["pickup_datetime"].dt.hour
).all():
    raise ValueError("Synthetic pickup-hour consistency failed.")

if not (
    synthetic["pickup_day_of_week"].astype(int)
    == synthetic["pickup_datetime"].dt.dayofweek
).all():
    raise ValueError("Synthetic pickup weekday consistency failed.")

if not (
    synthetic["is_weekend"].astype(bool)
    == (synthetic["pickup_datetime"].dt.dayofweek >= 5)
).all():
    raise ValueError("Synthetic weekend consistency failed.")

synthetic_cross_state = (
    synthetic["origin_state"].astype(str).str.casefold()
    != synthetic["destination_state"].astype(str).str.casefold()
)

if not (
    synthetic["is_cross_state"].astype(bool)
    == synthetic_cross_state
).all():
    raise ValueError("Synthetic cross-state consistency failed.")

print("Synthetic row count: PASSED")
print("Synthetic identifiers and source: PASSED")
print("Synthetic timestamps and target: PASSED")
print("Synthetic pickup calendar features: PASSED")
print("Synthetic cross-state indicator: PASSED")

# ------------------------------------------------------------
# 4. CREATE COMPARABLE FEATURE INVENTORY
# ------------------------------------------------------------

print("\n[4/6] Creating comparable feature inventory...")

features = [
    {
        "feature": "item_count",
        "real_column": "item_count",
        "synthetic_column": "item_count",
        "decision": "candidate",
        "reason": "Common shipment item-count feature.",
    },
    {
        "feature": "package_weight_kg",
        "real_column": "package_weight_kg_sum",
        "synthetic_column": "package_weight_kg",
        "decision": "candidate_with_missing_values",
        "reason": "Common physical feature; Olist has 16 missing totals.",
    },
    {
        "feature": "package_volume_cm3",
        "real_column": "package_volume_cm3_sum",
        "synthetic_column": "package_volume_cm3",
        "decision": "candidate_with_missing_values",
        "reason": "Common physical feature; Olist has 16 missing totals.",
    },
    {
        "feature": "pickup_hour",
        "real_column": "pickup_hour",
        "synthetic_column": "pickup_hour",
        "decision": "candidate",
        "reason": "Known at carrier handover or pickup prediction time.",
    },
    {
        "feature": "pickup_day_of_week",
        "real_column": "pickup_day_of_week",
        "synthetic_column": "pickup_day_of_week",
        "decision": "candidate",
        "reason": "Known at carrier handover or pickup prediction time.",
    },
    {
        "feature": "is_weekend",
        "real_column": "is_weekend",
        "synthetic_column": "is_weekend",
        "decision": "candidate",
        "reason": "Known from pickup date.",
    },
    {
        "feature": "is_cross_state",
        "real_column": "is_cross_state",
        "synthetic_column": "is_cross_state",
        "decision": "candidate",
        "reason": "Common route indicator.",
    },
    {
        "feature": "purchase_to_carrier_hours",
        "real_column": "purchase_to_carrier_hours",
        "synthetic_column": "purchase_to_carrier_hours",
        "decision": "candidate_if_prediction_at_handover",
        "reason": "Only available once carrier handover/pickup has occurred.",
    },
    {
        "feature": "distance_km",
        "real_column": "",
        "synthetic_column": "distance_km",
        "decision": "exclude_from_shared_model",
        "reason": "No equivalent validated distance in Olist processed data.",
    },
    {
        "feature": "freight_value",
        "real_column": "freight_value_brl",
        "synthetic_column": "freight_value",
        "decision": "exclude_from_shared_model",
        "reason": "Different currencies and pricing domains: BRL vs INR.",
    },
    {
        "feature": "seller_count",
        "real_column": "seller_count",
        "synthetic_column": "",
        "decision": "exclude_from_shared_model",
        "reason": "Not available in the synthetic dataset.",
    },
    {
        "feature": "actual_delivery_datetime",
        "real_column": "actual_delivery_datetime",
        "synthetic_column": "actual_delivery_datetime",
        "decision": "exclude_target_leakage",
        "reason": "Known only after the delivery outcome.",
    },
    {
        "feature": "actual_delivery_hours",
        "real_column": "actual_delivery_hours",
        "synthetic_column": "actual_delivery_hours",
        "decision": "target_only",
        "reason": "Prediction target; never use as a predictor.",
    },
    {
        "feature": "order_id_or_shipment_id",
        "real_column": "order_id",
        "synthetic_column": "shipment_id",
        "decision": "exclude_identifier",
        "reason": "Identifiers are not generalizable delivery predictors.",
    },
]

feature_df = pd.DataFrame(features)
feature_df.to_csv(FEATURE_FILE, index=False, encoding="utf-8")

# ------------------------------------------------------------
# 5. GENERATE VALIDATION SUMMARY
# ------------------------------------------------------------

print("\n[5/6] Generating validation summary...")

real_missing_weight = int(real["package_weight_kg_sum"].isna().sum())
real_missing_volume = int(real["package_volume_cm3_sum"].isna().sum())

summary = [
    "COMBINED PREPROCESSING VALIDATION REPORT",
    "=" * 70,
    "",
    "DATASET RECORD COUNTS",
    f"Real Olist: {len(real):,}",
    f"Synthetic India: {len(synthetic):,}",
    "",
    "REAL OLIST VALIDATION",
    "Row count: PASSED",
    "Unique order IDs: PASSED",
    "Source label: PASSED",
    "Timestamp and target consistency: PASSED",
    "Pickup calendar features: PASSED",
    "Cross-state consistency: PASSED",
    f"Missing package weight totals: {real_missing_weight}",
    f"Missing package volume totals: {real_missing_volume}",
    f"Source-confirmed negative purchase-to-carrier anomalies: {expected_negative_feature_count}",
    f"Purchase-to-carrier feature values converted to missing: {real_missing_purchase_to_carrier}",
    "Negative non-missing purchase-to-carrier feature values: 0",
    "Purchase-to-carrier anomaly handling: PASSED",
    "",
    "SYNTHETIC INDIA VALIDATION",
    "Row count: PASSED",
    "Unique shipment IDs: PASSED",
    "Source label: PASSED",
    "Timestamp and target consistency: PASSED",
    "Pickup calendar features: PASSED",
    "Cross-state consistency: PASSED",
    "",
    "TARGET DEFINITIONS",
    "Real Olist: Carrier handover to customer delivery.",
    "Synthetic India: Pickup to delivery.",
    "",
    "MODELLING DECISION",
    "Keep the two datasets separate for initial model development.",
    "Do not interpret synthetic model performance as real Indian performance.",
    "Use the feature inventory for comparable feature experiments.",
    "Do not use post-delivery fields as predictors.",
    "",
    "COMPARABLE FEATURE INVENTORY",
    str(FEATURE_FILE),
    "",
    "CONCLUSION",
    "Both processed datasets passed independent validation.",
]

REPORT_FILE.write_text("\n".join(summary), encoding="utf-8")

# ------------------------------------------------------------
# 6. PRINT RESULTS
# ------------------------------------------------------------

print("\n[6/6] Final results...")

print("\n" + "\n".join(summary))

print("\nFEATURE INVENTORY:")
print(feature_df[["feature", "decision"]].to_string(index=False))

print("\nOUTPUT FILES:")
print(REPORT_FILE)
print(FEATURE_FILE)

print("\nCOMBINED PREPROCESSING VALIDATION PASSED.")
