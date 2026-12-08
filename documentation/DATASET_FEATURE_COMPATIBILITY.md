# Dataset Feature Compatibility

## 1. Common Prediction Target

actual_delivery_hours

Duration between carrier handover/pickup and actual customer delivery,
expressed in hours.

Olist:
order_delivered_customer_date - order_delivered_carrier_date

Synthetic:
actual_delivery_datetime - pickup_datetime

## 2. Shared Model Features

| Feature | Type | Olist Source | Synthetic Source |
|---|---|---|---|
| distance_km | Numeric | Seller/customer coordinates | Generated route distance |
| package_weight_kg | Numeric | Product weight | Generated package weight |
| package_volume_cm3 | Numeric | Product dimensions | Generated dimensions |
| item_count | Numeric | Order item rows | Generated item count |
| pickup_hour | Numeric | Carrier handover timestamp | Pickup timestamp |
| pickup_day_of_week | Numeric | Carrier handover timestamp | Pickup timestamp |
| is_weekend | Boolean | Derived from handover date | Derived from pickup date |
| purchase_to_carrier_hours | Numeric | Purchase-to-carrier duration | Generated processing duration |
| is_cross_state | Boolean | Seller/customer states | Generated states |

## 3. Metadata Only

- shipment_id
- dataset_source
- origin_city
- origin_state
- destination_city
- destination_state
- country_code
- freight_value
- pickup_datetime
- actual_delivery_datetime

These fields must not automatically become model predictors.

## 4. Important Source Differences

- Olist is Brazilian e-commerce data from 2016-2018.
- Synthetic data represents Indian courier scenarios.
- Olist freight_value is in Brazilian currency; synthetic freight values
  may use Indian currency. Therefore freight_value is excluded from
  shared predictors.
- Olist has seller and customer ZIP-code prefixes for approximate
  geographic distance estimation.
- Olist product weights and dimensions may be missing.
- Olist order items must be joined with products to derive package
  characteristics.

## 5. Geographic Distance

For Olist, estimate straight-line distance using seller and customer
coordinates derived from ZIP-code-prefix geolocation data.

This is not road distance and must be documented as an approximation.

For synthetic records, generate route distance explicitly.

## 6. Missing Values

Do not invent missing real-world measurements.

Record missing-value counts and apply preprocessing using training data
only. Evaluate missingness and imputation separately by dataset source.

## 7. Leakage Prevention

Never use:
- actual_delivery_datetime
- actual_delivery_hours
- delivery status determined after pickup
- customer reviews
- actual delivery outcome information

as prediction-time features.

## 8. Evaluation

Evaluate real and synthetic datasets separately.

Do not assume synthetic validation performance represents real-world
performance. Assess feature distributions and domain differences before
any combined training experiment.

## Finalized Dataset Compatibility Notes

### Synthetic dataset metadata

The finalized synthetic dataset contains `purchase_datetime` in addition to the previously documented columns.

- `purchase_datetime`: metadata timestamp representing the purchase/order time.
- `pickup_datetime`: simulated carrier pickup/handover timestamp.
- `purchase_to_carrier_hours`: elapsed time between purchase and pickup; a candidate predictor only when available at prediction time.
- In the processed Olist data, 165 source-confirmed negative values are converted to missing values. Original source timestamps are retained.
- The synthetic dataset passed purchase-to-carrier consistency validation without missing required values.
- `actual_delivery_datetime`: outcome timestamp; never use as a prediction feature.
- `actual_delivery_hours`: target; never use as a prediction feature.
- `dataset_source`: source/audit metadata, not an automatic model predictor.

### Route distribution

The generator targets an approximate 40% same-state and 60% cross-state route mix. The validated generated file contains:
- Same-state: 19,864 records (39.73%).
- Cross-state: 30,136 records (60.27%).

This is a deliberate synthetic sampling design, not a measured estimate of Indian courier traffic.

### Real Olist preprocessing anomaly policy

The processed Olist dataset contains 96,437 valid delivery records. Source inspection identified 165 negative purchase-to-carrier durations caused by inconsistent original timestamps.

These values are converted to missing values in the processed `purchase_to_carrier_hours` feature. Original timestamps and valid delivery targets are retained. The processed feature contains no negative non-missing values.

This handling does not remove the affected shipment records and does not alter the delivery target.

### Validation and evaluation safeguards

The regenerated 50,000-row synthetic CSV passed independent structural and consistency validation. The processed Olist dataset also passed timestamp, target, source-label, feature-anomaly, and calendar-feature validation.

Keep real Olist and synthetic Indian data identifiable and evaluate them separately. The synthetic delivery target is generated from programmed assumptions and may produce artificially learnable patterns. Strong synthetic validation metrics do not establish real-world predictive performance.

Do not use outcome timestamps, actual duration, post-delivery status, reviews, or other post-pickup information as model inputs. Fit imputers, encoders, scalers, and other preprocessing steps using training data only.
