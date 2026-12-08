from pathlib import Path
import shutil

root = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
docs = root / "documentation"

changes = {
    "COMBINED_EDA_FINDINGS.md": [
        (
'''- Negative durations: 23.
- Zero durations: 9.
- Missing or invalid endpoint durations: 9.''',
'''- Negative delivery-target durations: 23 (excluded from valid target records).
- Zero delivery-target durations: 9 (excluded from valid target records).
- Missing or invalid endpoint durations: 9.
- Separately, preprocessing identified 165 negative purchase-to-carrier feature durations in the source timestamps. These are feature anomalies, not negative delivery targets; their processed feature values were converted to missing values.'''
        ),
        (
'''Phase 6 is ready for closure.

Next phase:
Phase 7 - Data Preprocessing.''',
'''Phase 6 - Exploratory Data Analysis: complete.

Phase 7 - Data Preprocessing: complete after independent validation of both processed datasets and verification of preprocessing artifacts.

Preprocessing anomaly policy:
- Preserve all 96,437 valid Olist delivery records and their original timestamp fields.
- Preserve the valid carrier-handover-to-customer-delivery target.
- Convert the 165 source-confirmed negative purchase-to-carrier feature values to missing values in the processed feature column.
- Do not treat these 165 feature anomalies as negative delivery-target records.
- Keep the 50,000-row synthetic dataset separately identifiable.

Next phase:
Phase 8 - Feature Engineering.'''
        ),
    ],

    "REAL_OLIST_EDA_FINDINGS.md": [
        (
'''Only delivered orders with valid positive target durations were included in the current target analysis.

## 3. Target distribution''',
'''Only delivered orders with valid positive target durations were included in the current target analysis.

## 3. Preprocessing timestamp anomaly investigation

A separate preprocessing investigation examined the relationship between purchase time and carrier-handover time.

- Source-confirmed negative purchase-to-carrier durations: 165 records among the 96,437 retained delivery records.
- These inconsistencies were present in the original Olist orders CSV, not introduced by preprocessing.
- The affected original timestamps are preserved for traceability.
- The processed `purchase_to_carrier_hours` feature is set to missing for these 165 records.
- All other non-missing values of this feature are non-negative.
- The valid `actual_delivery_hours` target is preserved and remains positive for all 96,437 processed records.

These 165 feature anomalies are distinct from the 23 negative delivery-target durations excluded during target construction. They must not be combined into one anomaly count.

## 4. Target distribution'''
        ),
    ],

    "DATASET_FEATURE_COMPATIBILITY.md": [
        (
'''- `purchase_to_carrier_hours`: elapsed time between purchase and pickup; a candidate predictor when available at prediction time.
- `actual_delivery_datetime`: outcome timestamp; never use as a prediction feature.''',
'''- `purchase_to_carrier_hours`: elapsed time between purchase and pickup; a candidate predictor only when available at prediction time.
- In the processed Olist data, 165 source-confirmed negative values are converted to missing values. Original source timestamps are retained.
- The synthetic dataset passed purchase-to-carrier consistency validation without missing required values.
- `actual_delivery_datetime`: outcome timestamp; never use as a prediction feature.'''
        ),
        (
'''### Validation and evaluation safeguards

The regenerated 50,000-row synthetic CSV passed independent structural and consistency validation.''',
'''### Real Olist preprocessing anomaly policy

The processed Olist dataset contains 96,437 valid delivery records. Source inspection identified 165 negative purchase-to-carrier durations caused by inconsistent original timestamps.

These values are converted to missing values in the processed `purchase_to_carrier_hours` feature. Original timestamps and valid delivery targets are retained. The processed feature contains no negative non-missing values.

This handling does not remove the affected shipment records and does not alter the delivery target.

### Validation and evaluation safeguards

The regenerated 50,000-row synthetic CSV passed independent structural and consistency validation. The processed Olist dataset also passed timestamp, target, source-label, feature-anomaly, and calendar-feature validation.'''
        ),
    ],
}

for filename, replacements in changes.items():
    path = docs / filename

    if not path.exists():
        raise FileNotFoundError(f"Documentation file missing: {path}")

    original = path.read_text(encoding="utf-8")
    updated = original

    for old, new in replacements:
        count = updated.count(old)

        if count != 1:
            raise RuntimeError(
                f"{filename}: expected one matching section, found {count}. "
                "No documentation files have been written by this patch."
            )

        updated = updated.replace(old, new, 1)

    backup = path.with_suffix(path.suffix + ".before_phase7_update.bak")

    if not backup.exists():
        shutil.copy2(path, backup)

    path.write_text(updated, encoding="utf-8")

    print(f"UPDATED: {filename}")
    print(f"BACKUP:  {backup.name}")
    print(f"REPLACEMENTS: {len(replacements)}")

print("\nAll three documentation files updated.")
