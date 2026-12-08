from pathlib import Path
import shutil

project = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
script = project / "ml" / "preprocessing" / "validate_processed_datasets.py"

source = script.read_text(encoding="utf-8")

replacements = [
(
'''SYNTHETIC_FILE = DATA_DIR / "synthetic_india_processed.csv"

REPORT_FILE''',
'''SYNTHETIC_FILE = DATA_DIR / "synthetic_india_processed.csv"

REAL_RAW_ORDERS = (
    PROJECT / "dataset" / "raw" / "real"
    / "olist_brazilian_ecommerce"
    / "olist_orders_dataset.csv"
)

REPORT_FILE'''
),
(
'''real = pd.read_csv(REAL_FILE)
synthetic = pd.read_csv(SYNTHETIC_FILE)

print(f"Real Olist records: {len(real):,}")''',
'''real = pd.read_csv(REAL_FILE)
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

print(f"Real Olist records: {len(real):,}")'''
),
(
'''if (real["purchase_to_carrier_hours"] < 0).any():
    raise ValueError("Olist contains negative purchase-to-carrier durations.")

if not (''',
'''real_purchase_to_carrier = real["purchase_to_carrier_hours"]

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

if not ('''
),
(
'''print("Olist timestamps and target: PASSED")
print("Olist pickup calendar features: PASSED")''',
'''print("Olist timestamps and target: PASSED")
print("Olist purchase-to-carrier anomaly handling: PASSED")
print("Olist pickup calendar features: PASSED")'''
),
(
'''real_missing_volume = int(real["package_volume_cm3_sum"].isna().sum())

summary = [''',
'''real_missing_volume = int(real["package_volume_cm3_sum"].isna().sum())

summary = ['''
),
(
'''    f"Missing package volume totals: {real_missing_volume}",
    "",
    "SYNTHETIC INDIA VALIDATION",''',
'''    f"Missing package volume totals: {real_missing_volume}",
    f"Source-confirmed negative purchase-to-carrier anomalies: {expected_negative_feature_count}",
    f"Purchase-to-carrier feature values converted to missing: {real_missing_purchase_to_carrier}",
    "Negative non-missing purchase-to-carrier feature values: 0",
    "Purchase-to-carrier anomaly handling: PASSED",
    "",
    "SYNTHETIC INDIA VALIDATION",'''
),
]

for old, new in replacements:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one match; found {count}. "
            "No changes were saved."
        )

backup = script.with_suffix(".py.before_anomaly_validator_fix.bak")

if not backup.exists():
    shutil.copy2(script, backup)

for old, new in replacements:
    source = source.replace(old, new, 1)

script.write_text(source, encoding="utf-8")

print("Combined validator updated successfully.")
print("Backup:", backup)
print("Replacements:", len(replacements))
