# Feature Engineering Report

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
