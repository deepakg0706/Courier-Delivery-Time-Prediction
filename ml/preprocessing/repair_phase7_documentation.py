from pathlib import Path
import shutil

root = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
docs = root / "documentation"

updates = {
    "REAL_OLIST_EDA_FINDINGS.md": (
        "## 3. Target distribution",
        """### Preprocessing timestamp anomaly investigation

A separate preprocessing investigation examined the relationship between purchase time and carrier-handover time.

- Source-confirmed negative purchase-to-carrier durations: 165 records among the 96,437 retained delivery records.
- These inconsistencies were present in the original Olist orders CSV, not introduced by preprocessing.
- The affected original timestamps are preserved for traceability.
- The processed `purchase_to_carrier_hours` feature is set to missing for these 165 records.
- All other non-missing values of this feature are non-negative.
- The valid `actual_delivery_hours` target is preserved and remains positive for all 96,437 processed records.

These 165 feature anomalies are distinct from the 23 negative delivery-target durations excluded during target construction. They must not be combined into one anomaly count.

## 3. Target distribution"""
    ),

    "DATASET_FEATURE_COMPATIBILITY.md": (
        """- `purchase_to_carrier_hours`: elapsed time between purchase and pickup; a candidate predictor when available at prediction time.
- `actual_delivery_datetime`: outcome timestamp; never use as a prediction feature.""",
        """- `purchase_to_carrier_hours`: elapsed time between purchase and pickup; a candidate predictor only when available at prediction time.
- In the processed Olist data, 165 source-confirmed negative values are converted to missing values. Original source timestamps are retained.
- The synthetic dataset passed purchase-to-carrier consistency validation without missing required values.
- `actual_delivery_datetime`: outcome timestamp; never use as a prediction feature."""
    )
}

compatibility_extra = (
    """### Validation and evaluation safeguards

The regenerated 50,000-row synthetic CSV passed independent structural and consistency validation.""",
    """### Real Olist preprocessing anomaly policy

The processed Olist dataset contains 96,437 valid delivery records. Source inspection identified 165 negative purchase-to-carrier durations caused by inconsistent original timestamps.

These values are converted to missing values in the processed `purchase_to_carrier_hours` feature. Original timestamps and valid delivery targets are retained. The processed feature contains no negative non-missing values.

This handling does not remove the affected shipment records and does not alter the delivery target.

### Validation and evaluation safeguards

The regenerated 50,000-row synthetic CSV passed independent structural and consistency validation. The processed Olist dataset also passed timestamp, target, source-label, feature-anomaly, and calendar-feature validation."""
)

# Prepare and validate all changes before writing anything.
prepared = {}

for filename, (old, new) in updates.items():
    path = docs / filename
    if not path.exists():
        raise FileNotFoundError(path)

    original = path.read_text(encoding="utf-8")

    if original.count(old) != 1:
        raise RuntimeError(
            f"{filename}: expected exactly one insertion/replacement anchor; "
            f"found {original.count(old)}. No files written."
        )

    updated = original.replace(old, new, 1)

    if filename == "DATASET_FEATURE_COMPATIBILITY.md":
        old_extra, new_extra = compatibility_extra
        if updated.count(old_extra) != 1:
            raise RuntimeError(
                f"{filename}: expected exactly one validation heading anchor; "
                f"found {updated.count(old_extra)}. No files written."
            )
        updated = updated.replace(old_extra, new_extra, 1)

    prepared[filename] = (path, original, updated)

# Write only after all checks have passed.
for filename, (path, original, updated) in prepared.items():
    backup = path.with_suffix(path.suffix + ".before_phase7_repair.bak")

    if not backup.exists():
        shutil.copy2(path, backup)

    path.write_text(updated, encoding="utf-8")

    print(f"UPDATED: {filename}")
    print(f"BACKUP: {backup.name}")

print("\nPHASE 7 DOCUMENTATION REPAIR COMPLETED.")
