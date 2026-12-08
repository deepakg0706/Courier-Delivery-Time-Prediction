from pathlib import Path
import shutil

script = Path(
    r"C:\Projects\Courier-Delivery-Time-Prediction\ml\preprocessing\preprocess_real_olist.py"
)

source = script.read_text(encoding="utf-8")

old_feature = '''merged["purchase_to_carrier_hours"] = (
    merged["order_delivered_carrier_date"]
    - merged["order_purchase_timestamp"]
).dt.total_seconds() / 3600
'''

new_feature = '''merged["purchase_to_carrier_hours"] = (
    merged["order_delivered_carrier_date"]
    - merged["order_purchase_timestamp"]
).dt.total_seconds() / 3600

# Preserve source timestamps, but do not use impossible negative
# purchase-to-carrier durations as model feature values.
negative_purchase_to_carrier_count = int(
    (merged["purchase_to_carrier_hours"] < 0).sum()
)

merged.loc[
    merged["purchase_to_carrier_hours"] < 0,
    "purchase_to_carrier_hours"
] = float("nan")
'''

old_validation = '''if not np.isfinite(processed["actual_delivery_hours"]).all():
    raise ValueError("Non-finite target values detected.")
'''

new_validation = '''if not np.isfinite(processed["actual_delivery_hours"]).all():
    raise ValueError("Non-finite target values detected.")

if (processed["purchase_to_carrier_hours"].dropna() < 0).any():
    raise ValueError("Negative purchase-to-carrier feature values remain.")

if processed["purchase_to_carrier_hours"].isna().sum() < negative_purchase_to_carrier_count:
    raise ValueError("Unexpected missing-feature count after anomaly handling.")
'''

old_report = '''    f"Negative durations: {negative_duration_count:,}",
    f"Zero durations: {zero_duration_count:,}",
    "",
    "PROCESSED DATASET",
'''

new_report = '''    f"Negative target durations: {negative_duration_count:,}",
    f"Zero target durations: {zero_duration_count:,}",
    f"Negative purchase-to-carrier feature values converted to missing: {negative_purchase_to_carrier_count:,}",
    "",
    "PROCESSED DATASET",
'''

old_missing_report = '''    f"Missing volume values: {processed['package_volume_cm3_sum'].isna().sum()}",
    "",
    "TARGET STATISTICS (HOURS)",
'''

new_missing_report = '''    f"Missing volume values: {processed['package_volume_cm3_sum'].isna().sum()}",
    f"Missing purchase-to-carrier feature values: {processed['purchase_to_carrier_hours'].isna().sum()}",
    "",
    "TARGET STATISTICS (HOURS)",
'''

replacements = [
    (old_feature, new_feature, "feature calculation"),
    (old_validation, new_validation, "feature validation"),
    (old_report, new_report, "timestamp report"),
    (old_missing_report, new_missing_report, "missing-value report"),
]

for old, new, description in replacements:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one match for {description}; found {count}. "
            "No changes were saved."
        )

backup = script.with_suffix(".py.before_anomaly_fix.bak")
if not backup.exists():
    shutil.copy2(script, backup)

for old, new, description in replacements:
    source = source.replace(old, new, 1)

script.write_text(source, encoding="utf-8")

print("Preprocessing script updated successfully.")
print("Backup:", backup)
print("Applied changes:", len(replacements))
