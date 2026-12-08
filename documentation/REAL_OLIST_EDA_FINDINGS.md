# Real Olist Dataset — EDA Findings

## 1. Dataset overview

Source: Brazilian Olist e-commerce dataset, 2016–2018.

| Table | Rows |
|---|---:|
| Orders | 99,441 |
| Order items | 112,650 |
| Products | 32,951 |
| Customers | 99,441 |
| Sellers | 3,095 |

## 2. Target definition

The real-data target is:

`actual_delivery_hours = order_delivered_customer_date - order_delivered_carrier_date`

This measures carrier-handover-to-customer-delivery duration. It is not warehouse-pickup-to-delivery duration.

- Delivered orders: 96,478
- Valid positive durations: 96,437
- Negative durations excluded: 23
- Zero durations excluded: 9
- Missing endpoint durations: 9

### Preprocessing timestamp anomaly investigation

A separate preprocessing investigation examined the relationship between purchase time and carrier-handover time.

- Source-confirmed negative purchase-to-carrier durations: 165 records among the 96,437 retained delivery records.
- These inconsistencies were present in the original Olist orders CSV, not introduced by preprocessing.
- The affected original timestamps are preserved for traceability.
- The processed `purchase_to_carrier_hours` feature is set to missing for these 165 records.
- All other non-missing values of this feature are non-negative.
- The valid `actual_delivery_hours` target is preserved and remains positive for all 96,437 processed records.

These 165 feature anomalies are distinct from the 23 negative delivery-target durations excluded during target construction. They must not be combined into one anomaly count.

## 3. Target distribution

| Statistic | Hours |
|---|---:|
| Mean | 224.0201 |
| Standard deviation | 210.2057 |
| Minimum | 0.0003 |
| 1st percentile | 19.5961 |
| 5th percentile | 26.9971 |
| 25th percentile | 98.4683 |
| Median | 170.4139 |
| 75th percentile | 288.7325 |
| 90th percentile | 453.6513 |
| 95th percentile | 581.0326 |
| 99th percentile | 983.6618 |
| Maximum | 4924.5833 |

The distribution is right-skewed. The IQR method flags 5,067 observations (5.25%) above its upper bound of 574.1288 hours.

These are potential outliers, not automatically invalid records. Investigate them before deciding whether any exclusions are justified.

## 4. Missing data

Important missing-value observations:

- Carrier handover timestamp: 1,783 orders (1.79%).
- Customer delivery timestamp: 2,965 orders (2.98%).
- Product weight and dimensions: 2 records each (approximately 0.01%).
- Aggregated order weight and volume: 16 analysis rows each (0.02%).

Only delivered orders with valid positive target durations were included in the current target analysis.

## 5. Exploratory correlations

Spearman correlation with actual delivery duration:

| Feature | Correlation |
|---|---:|
| Freight value sum | +0.4077 |
| Package weight sum | +0.0599 |
| Package volume sum | +0.0395 |
| Item count | -0.0411 |
| Seller count | -0.0335 |

These are exploratory associations, not causal effects or proof of predictive value.

Freight value is denominated in Brazilian currency. Do not combine it directly with synthetic Indian-currency freight values.

## 6. Duplicate identifier interpretation

Repeated identifiers in relational tables are not automatically data-quality errors:

- Orders can contain multiple order-item rows.
- `order_item_id` is an item sequence within an order, not a globally unique identifier.
- Product and seller identifiers can appear in multiple order items.
- A customer can place multiple orders, so `customer_unique_id` can repeat.

Use the correct composite keys and table-specific uniqueness rules when validating records.

## 7. Origin and destination limitation

The exploratory order-level analysis currently selects the first seller associated with each order as its origin reference.

For multi-seller orders, this is only an approximation. It must not be represented as a verified single shipment origin. The `seller_count` field should be retained for investigation.

## 8. Initial feature decisions

Potential candidates, subject to prediction-time availability and further validation:

- Item count.
- Seller count.
- Aggregated product weight.
- Aggregated product volume.
- Origin and destination geography, with the multi-seller limitation.
- Cross-state indicator, derived from valid origin and destination states.
- Freight value, subject to currency and pricing-policy limitations.
- Pre-handover elapsed time, if reliably calculated from timestamps available at prediction time.

Do not use:

- Actual customer-delivery timestamp.
- Actual delivery duration as an input.
- Post-delivery status or review information.
- Any information created only after the prediction timestamp.

Fit imputation, encoding, scaling, and other preprocessing operations on training data only.

## 9. Domain limitations

Olist represents Brazilian e-commerce deliveries from 2016–2018. The synthetic dataset represents simulated Indian courier routes.

Keep both sources identifiable and evaluate them separately. Differences in country, period, route mix, target generation, and feature definitions may cause substantial domain shift.

Synthetic model performance is not evidence of real-world Indian courier accuracy.
