from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

DOCS = ROOT / "documentation"
FEATURE_DIR = ROOT / "dataset" / "processed" / "features"
PREPROCESS_DIR = ROOT / "dataset" / "processed" / "preprocessing"

DOCS.mkdir(parents=True, exist_ok=True)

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

PHASE8_SECTION = """
## Phase 8 - Feature Engineering

### 8.1 Prediction scenario

The model prediction scenario is at pickup or carrier handover.

For the real Olist dataset, the target measures carrier handover to customer
delivery. For the synthetic India dataset, the target measures pickup to
delivery. These datasets are retained separately for initial model training
and evaluation because their operational definitions and distributions differ.

### 8.2 Shared candidate features

The initial shared candidate feature list contains:

1. item_count
2. package_weight_kg
3. package_volume_cm3
4. pickup_hour_sin
5. pickup_hour_cos
6. pickup_day_of_week_sin
7. pickup_day_of_week_cos
8. is_weekend
9. is_cross_state
10. purchase_to_carrier_hours

The original pickup hour and weekday are transformed using cyclic sine and
cosine encodings. The original calendar columns remain available in the
preprocessing datasets for traceability.

### 8.3 Missing-value policy

Feature engineering does not impute missing values.

The real Olist engineered dataset preserves:
- 16 missing package weight values
- 16 missing package volume values
- 165 missing purchase-to-carrier duration values

The synthetic India engineered dataset has no missing values in these
features.

The 165 missing Olist purchase-to-carrier values represent source-confirmed
negative timestamp anomalies converted to missing during preprocessing.
Original timestamps and valid delivery targets remain preserved.

Imputation must be fitted using training data only, after the data split.
Validation and test records must not influence imputation parameters.

### 8.4 Cyclic feature engineering

Pickup hour is encoded as:

- pickup_hour_sin = sin(2 * pi * pickup_hour / 24)
- pickup_hour_cos = cos(2 * pi * pickup_hour / 24)

Pickup weekday is encoded as:

- pickup_day_of_week_sin = sin(2 * pi * weekday / 7)
- pickup_day_of_week_cos = cos(2 * pi * weekday / 7)

These encodings represent the circular relationship between adjacent hours
and weekdays.

### 8.5 Leakage prevention

The following are not model predictors:
- record identifiers
- dataset_source
- actual_delivery_hours
- actual_delivery_datetime
- purchase_datetime
- pickup_datetime
- freight value
- synthetic-only distance
- Olist-only seller count

The target actual_delivery_hours is retained separately from the predictor
list.

The selected prediction scenario assumes pickup or carrier handover has
occurred. Therefore, purchase_to_carrier_hours and pickup-time calendar
features are available at prediction time. They must not be used in a model
that predicts delivery time at purchase time.

### 8.6 Features excluded from the initial shared model

- distance_km: available only in the synthetic dataset and not validated as
  a comparable feature in the Olist dataset.
- freight_value: currencies and pricing domains differ between datasets.
- seller_count: not available in the synthetic dataset.
- package density: excluded from the initial shared model because observed
  distributions contain extreme values and require separate investigation.

These features may be considered in dataset-specific experiments later.

### 8.7 Dataset separation

Real Olist and synthetic India datasets must initially be trained and
evaluated separately.

Olist represents Brazilian historical e-commerce carrier-to-customer
transit. Synthetic India represents simulated Indian pickup-to-delivery
durations. Synthetic model performance must not be presented as evidence
of actual Indian courier performance.

### 8.8 Generated artifacts

- dataset/processed/features/real_olist_features.csv
- dataset/processed/features/synthetic_india_features.csv
- dataset/processed/features/feature_engineering_manifest.json

### 8.9 Phase 8 validation

Both engineered datasets passed checks for:
- expected row counts and exact schema
- source labels and record identifiers
- target preservation and positive target values
- feature-value preservation
- missing-value preservation
- cyclic feature ranges
- boolean feature values
- no infinite numeric values
- exclusion of identifiers and target leakage from predictors

Phase 8 is complete. Model training must apply train-only preprocessing
and maintain separate initial experiments for the real and synthetic data.
"""

REPORT = """# Feature Engineering Report

## 1. Objective

Prepare consistent candidate predictor columns for delivery-time regression
while preserving dataset provenance, missing values, and target integrity.

## 2. Prediction scenario

Prediction is performed at pickup or carrier handover.

The Olist target is carrier-handover-to-customer delivery duration.
The synthetic India target is pickup-to-delivery duration.

The datasets are not merged for initial model training.

## 3. Shared candidate feature list

| Feature | Description |
|---|---|
| item_count | Number of shipment items |
| package_weight_kg | Package weight in kilograms |
| package_volume_cm3 | Package volume in cubic centimetres |
| pickup_hour_sin | Cyclic pickup-hour encoding |
| pickup_hour_cos | Cyclic pickup-hour encoding |
| pickup_day_of_week_sin | Cyclic weekday encoding |
| pickup_day_of_week_cos | Cyclic weekday encoding |
| is_weekend | Pickup occurred on a weekend |
| is_cross_state | Origin and destination are in different states |
| purchase_to_carrier_hours | Elapsed purchase-to-handover duration |

Target: `actual_delivery_hours`.

## 4. Missing-value policy

No imputation is performed during feature engineering.

| Feature | Real Olist missing | Synthetic India missing |
|---|---:|---:|
| package_weight_kg | 16 | 0 |
| package_volume_cm3 | 16 | 0 |
| purchase_to_carrier_hours | 165 | 0 |

The 165 missing Olist elapsed-time features represent source-confirmed
negative timestamp anomalies. They are retained as missing predictor values.
The delivery target is preserved.

Imputation must be fitted only on training partitions.

## 5. Excluded predictors

- Dataset and record identifiers
- Delivery target and actual delivery timestamp
- Purchase and pickup timestamps
- Freight value, because currencies and pricing domains differ
- Synthetic-only distance
- Olist-only seller count
- Package density, pending separate investigation

## 6. Leakage prevention

The target and post-delivery information are not predictors.

Pickup-time features and purchase-to-carrier duration are permitted only
because the selected prediction point is pickup or carrier handover.

A purchase-time prediction scenario would require a different feature list.

## 7. Dataset-specific modeling

Real Olist and synthetic India are evaluated separately initially.
Their target definitions, geographies, distributions, and data-generation
processes differ.

Synthetic performance is not evidence of real Indian courier accuracy.

## 8. Output artifacts

- `dataset/processed/features/real_olist_features.csv`
- `dataset/processed/features/synthetic_india_features.csv`
- `dataset/processed/features/feature_engineering_manifest.json`

## 9. Validation

The finalization script independently checks source row counts, feature
schema, record IDs, target preservation, missing-value counts, finite
numeric values, cyclic ranges, boolean fields, and manifest consistency.
"""

def ensure_section(path, section, heading):
    if not path.exists():
        raise FileNotFoundError(path)

    content = path.read_text(encoding="utf-8")

    if heading in content:
        print(f"Documentation section already exists: {path.name}")
        return

    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write("\n\n" + section.strip() + "\n")

    print(f"Documentation updated: {path.name}")

def validate_dataset(config):
    print("\n" + "=" * 75)
    print("VERIFYING", config["name"].upper())
    print("=" * 75)

    source = pd.read_csv(config["source"])
    output = pd.read_csv(config["output"])

    assert len(source) == config["rows"]
    assert len(output) == config["rows"]
    print("Source and output row counts: PASSED")

    expected_columns = [
        "dataset_source",
        "source_record_id",
        *FEATURES,
        TARGET,
    ]
    assert output.columns.tolist() == expected_columns
    print("Exact output schema: PASSED")

    assert output["dataset_source"].eq(config["source_label"]).all()
    assert output["source_record_id"].is_unique
    assert output["source_record_id"].tolist() == (
        source[config["id_column"]].tolist()
    )
    print("Source labels and record IDs: PASSED")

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

    weight_source = config["weight_column"]
    volume_source = config["volume_column"]

    pd.testing.assert_series_equal(
        output["package_weight_kg"].reset_index(drop=True),
        source[weight_source].rename("package_weight_kg").reset_index(drop=True),
        check_names=True,
    )
    pd.testing.assert_series_equal(
        output["package_volume_cm3"].reset_index(drop=True),
        source[volume_source].rename("package_volume_cm3").reset_index(drop=True),
        check_names=True,
    )
    print("Measurement values and missingness: PASSED")

    assert output["purchase_to_carrier_hours"].isna().equals(
        source["purchase_to_carrier_hours"].isna()
    )
    assert np.allclose(
        output["purchase_to_carrier_hours"].dropna().to_numpy(),
        source["purchase_to_carrier_hours"].dropna().to_numpy(),
    )
    print("Purchase-to-carrier values and missingness: PASSED")

    numeric = output[FEATURES].select_dtypes(include="number")
    assert not np.isinf(numeric.to_numpy(dtype=float)).any()
    print("No infinite numeric features: PASSED")

    assert output["pickup_hour_sin"].between(-1.0000001, 1.0000001).all()
    assert output["pickup_hour_cos"].between(-1.0000001, 1.0000001).all()
    assert output["pickup_day_of_week_sin"].between(-1.0000001, 1.0000001).all()
    assert output["pickup_day_of_week_cos"].between(-1.0000001, 1.0000001).all()
    print("Cyclic feature ranges: PASSED")

    assert output["is_weekend"].isin([True, False]).all()
    assert output["is_cross_state"].isin([True, False]).all()
    print("Boolean feature values: PASSED")

    expected_missing = config["missing"]
    actual_missing = output[FEATURES].isna().sum().to_dict()
    assert actual_missing == expected_missing
    print("Exact missing-value policy: PASSED")

    return {
        "dataset": config["name"],
        "rows": len(output),
        "features": len(FEATURES),
        "missing_values": actual_missing,
    }

configs = [
    {
        "name": "real_olist",
        "source": PREPROCESS_DIR / "real_olist_processed.csv",
        "output": FEATURE_DIR / "real_olist_features.csv",
        "rows": 96437,
        "id_column": "order_id",
        "weight_column": "package_weight_kg_sum",
        "volume_column": "package_volume_cm3_sum",
        "source_label": "real_olist_brazil",
        "missing": {
            "item_count": 0,
            "package_weight_kg": 16,
            "package_volume_cm3": 16,
            "pickup_hour_sin": 0,
            "pickup_hour_cos": 0,
            "pickup_day_of_week_sin": 0,
            "pickup_day_of_week_cos": 0,
            "is_weekend": 0,
            "is_cross_state": 0,
            "purchase_to_carrier_hours": 165,
        },
    },
    {
        "name": "synthetic_india",
        "source": PREPROCESS_DIR / "synthetic_india_processed.csv",
        "output": FEATURE_DIR / "synthetic_india_features.csv",
        "rows": 50000,
        "id_column": "shipment_id",
        "weight_column": "package_weight_kg",
        "volume_column": "package_volume_cm3",
        "source_label": "synthetic_india",
        "missing": {column: 0 for column in FEATURES},
    },
]

for config in configs:
    if not config["source"].exists():
        raise FileNotFoundError(config["source"])
    if not config["output"].exists():
        raise FileNotFoundError(config["output"])

ml_design = DOCS / "ML_DESIGN.md"
ensure_section(
    ml_design,
    PHASE8_SECTION,
    "## Phase 8 - Feature Engineering",
)

report_path = DOCS / "FEATURE_ENGINEERING_REPORT.md"
if report_path.exists():
    existing = report_path.read_text(encoding="utf-8")
    if existing != REPORT:
        backup = report_path.with_suffix(".before_phase8_update.bak")
        backup.write_text(existing, encoding="utf-8")
        report_path.write_text(REPORT, encoding="utf-8")
        print("Updated existing feature engineering report; backup created.")
    else:
        print("Feature engineering report already up to date.")
else:
    report_path.write_text(REPORT, encoding="utf-8")
    print("Created FEATURE_ENGINEERING_REPORT.md")

manifest_path = FEATURE_DIR / "feature_engineering_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

assert manifest["prediction_scenario"] == "at_pickup_or_carrier_handover"
assert manifest["target"] == TARGET
assert manifest["feature_columns"] == FEATURES
print("\nManifest prediction scenario, target and features: PASSED")

validation_results = [
    validate_dataset(config)
    for config in configs
]

print("\n" + "=" * 75)
print("PHASE 8 FINAL VERIFICATION")
print("=" * 75)

print("ML_DESIGN.md exists:", ml_design.exists())
print("FEATURE_ENGINEERING_REPORT.md exists:", report_path.exists())
print("Manifest exists:", manifest_path.exists())

assert ml_design.exists()
assert report_path.exists()
assert "Phase 8 - Feature Engineering" in ml_design.read_text(encoding="utf-8")
assert "## 9. Validation" in report_path.read_text(encoding="utf-8")

summary_path = FEATURE_DIR / "phase8_validation_summary.json"
summary_path.write_text(
    json.dumps(
        {
            "phase": 8,
            "status": "complete",
            "prediction_scenario": "at_pickup_or_carrier_handover",
            "target": TARGET,
            "features": FEATURES,
            "datasets": validation_results,
            "documentation": [
                str(ml_design),
                str(report_path),
            ],
        },
        indent=4,
    ),
    encoding="utf-8",
)

print("Final verification summary:", summary_path)
print("\nPHASE 8 DOCUMENTATION AND FINAL VALIDATION PASSED.")
