# Combined Exploratory Data Analysis Findings

## 1. Purpose

This document records the Exploratory Data Analysis (EDA) findings for both datasets used in the Courier Delivery Time Prediction project.

The project uses:
1. Real Brazilian e-commerce delivery data from Olist.
2. A simulated Indian courier shipment dataset.

These datasets must remain identifiable and must be evaluated separately because their geographical coverage, target distributions, collection methods, and target definitions differ.

---

## 2. Dataset Overview

| Property | Real Olist | Synthetic India |
|---|---:|---:|
| Records used for valid target analysis | 96,437 | 50,000 |
| Original source columns | 9 CSV files | 21 columns |
| Country | Brazil | India |
| Historical period | 2016–2018 | 2025–2026 |
| Origin cities | Derived from seller data | 25 |
| Destination cities | Derived from customer data | 25 |
| Origin states | Multiple Brazilian states | 14 |
| Destination states | Multiple Brazilian states | 14 |
| Missing values in analyzed target records | Investigated and filtered | 0 |
| Duplicate shipment IDs | Order-level identifiers | 0 |

Note: The synthetic EDA report includes a derived pickup_month field, which explains why its report displays 22 analysis columns while the original CSV contains 21 columns.

---

## 3. Target Definition and Important Differences

### 3.1 Real Olist target

Target:
actual_delivery_hours

Definition:
order_delivered_customer_date minus order_delivered_carrier_date.

This represents carrier-handover-to-customer delivery duration.

The carrier handover timestamp is used as a proxy because a universal warehouse pickup timestamp is not available in the dataset.

### 3.2 Synthetic India target

Target:
actual_delivery_hours

Definition:
actual_delivery_datetime minus pickup_datetime.

This represents pickup-to-delivery duration.

The target is generated using programmed assumptions and random noise.

### 3.3 Target compatibility limitation

The target names are identical, but their operational definitions are not identical.

The difference must be considered during:
- Dataset preprocessing.
- Feature engineering.
- Model training.
- Model comparison.
- Model evaluation.
- Documentation of model performance.

The two datasets must not be treated as perfectly interchangeable observations.

---

## 4. Delivery Duration Comparison

All values are in hours.

| Statistic | Real Olist | Synthetic India |
|---|---:|---:|
| Count | 96,437 | 50,000 |
| Mean | 224.0201 | 47.4539 |
| Standard deviation | 210.2057 | 33.5833 |
| Minimum | 0.0003 | 3.9612 |
| 1st percentile | 19.5961 | 8.0479 |
| 5th percentile | 26.9971 | 10.4884 |
| 25th percentile | 98.4683 | 18.4638 |
| Median | 170.4139 | 39.7205 |
| 75th percentile | 288.7325 | 68.5149 |
| 90th percentile | 453.6513 | 94.5614 |
| 95th percentile | 581.0326 | 111.5039 |
| 99th percentile | 983.6618 | 145.0827 |
| Maximum | 4,924.5833 | 240.0000 |

Interpretation:

- Olist has a substantially longer delivery-time distribution.
- Synthetic India has a shorter simulated delivery-time distribution.
- The synthetic maximum is capped at 240 hours.
- Olist contains a long upper tail.
- These differences indicate domain and generation differences that must be considered during modeling.

---

## 5. Data Quality Findings

### 5.1 Real Olist

- Original orders: 99,441.
- Delivered orders: 96,478.
- Valid positive delivery-duration records: 96,437.
- Negative delivery-target durations: 23 (excluded from valid target records).
- Zero delivery-target durations: 9 (excluded from valid target records).
- Missing or invalid endpoint durations: 9.
- Separately, preprocessing identified 165 negative purchase-to-carrier feature durations in the source timestamps. These are feature anomalies, not negative delivery targets; their processed feature values were converted to missing values.
- Total invalid duration records among delivered orders: 41.
- Product weight and dimension fields have very few missing values.
- Repeated order IDs in order-item data are expected because orders can contain multiple items.
- Repeated customer, seller, and product identifiers are expected relational behavior.

### 5.2 Synthetic India

- Records: 50,000.
- Missing values: 0.
- Duplicate rows: 0.
- Duplicate shipment IDs: 0.
- Unique shipment IDs: 50,000.
- Dataset source label: synthetic_india.
- Target timestamp chronology: validated.
- Target duration consistency: validated.
- Calendar feature consistency: validated.
- Cross-state feature consistency: validated.

Both datasets passed their respective initial data-quality investigations, subject to the documented limitations.

---

## 6. Outlier Analysis

### 6.1 Real Olist

- IQR upper bound: 574.1288 hours.
- Potential IQR outliers: 5,067.
- Potential outlier percentage: 5.25%.

### 6.2 Synthetic India

- IQR lower bound: -56.6128 hours.
- IQR upper bound: 143.5915 hours.
- Potential IQR outliers: 536.
- Potential outlier percentage: 1.07%.

Decision:

Do not automatically remove potential outliers.

Investigate extreme observations, validate timestamp consistency, and evaluate model sensitivity to extreme delivery durations. Preserve legitimate long deliveries.

---

## 7. Feature Correlation Findings

### 7.1 Real Olist

Spearman correlation with delivery duration:

| Feature | Correlation |
|---|---:|
| Freight value sum | 0.4077 |
| Package weight sum | 0.0599 |
| Item count | -0.0411 |
| Seller count | -0.0335 |
| Package volume sum | 0.0395 |

Freight value has a moderate positive association with delivery duration.

Important limitations:
- Freight values are in Brazilian Real (BRL).
- Freight value can reflect pricing policy, route, and order composition.
- The first seller is used as an exploratory origin proxy for multi-seller orders.
- Correlation does not establish causation or guarantee predictive usefulness.

### 7.2 Synthetic India

Spearman correlation with delivery duration:

| Feature | Correlation |
|---|---:|
| Distance | 0.929952 |
| Freight value | 0.916499 |
| Pickup day of week | 0.031323 |
| Item count | 0.027339 |
| Package weight | 0.021048 |
| Pickup hour | 0.011592 |
| Purchase-to-carrier hours | 0.004964 |
| Package volume | -0.001511 |

Interpretation:

Distance and freight value have strong correlations in the synthetic dataset. These relationships may reflect the programmed target-generation formula.

Synthetic correlations and model scores must not be represented as proof of real-world courier performance.

---

## 8. Synthetic Route Analysis

| Route type | Records | Percentage | Mean duration |
|---|---:|---:|---:|
| Same-state | 19,864 | 39.73% | 18.86 hours |
| Cross-state | 30,136 | 60.27% | 66.30 hours |

Cross-state routes have a substantially higher simulated delivery duration.

This is consistent with the synthetic generation assumptions and must not be interpreted as measured Indian courier performance.

---

## 9. Geographic and Temporal Coverage

### Real Olist
- Brazilian origin and destination geography.
- Historical records from 2016–2018.
- First seller used as an approximate origin for exploratory analysis.
- Customer location used as destination.

### Synthetic India
- 25 Indian cities.
- 14 states.
- Same-state and cross-state routes.
- Pickup dates from 2025-01-01 through 2026-12-31.
- 50,000 simulated shipment records.

Monthly delivery statistics and charts were generated for the synthetic dataset.

---

## 10. Prediction-Time Feature Availability and Leakage Prevention

Candidate features must be evaluated according to the exact time at which a prediction is requested.

Potential candidate features:
- Distance.
- Package weight.
- Package volume.
- Item count.
- Pickup hour.
- Pickup day of week.
- Weekend indicator.
- Cross-state indicator.
- Purchase-to-carrier elapsed time, only if already known at prediction time.

Features requiring special investigation:
- Freight value, because currency and pricing policy differ.
- Origin geography for Olist multi-seller orders.
- Any timestamp or status that may only become available after the prediction point.

Do not use:
- actual_delivery_datetime.
- actual_delivery_hours as a predictor.
- Post-delivery reviews.
- Post-delivery statuses.
- Any information that would not be available at the prediction time.
- dataset_source as a predictive feature.

Shipment identifiers must not be treated as predictive features.

---

## 11. Dataset Integration Strategy

Decision:

Keep real and synthetic data separately identifiable.

The project must:
1. Preserve original source datasets.
2. Create separate processed datasets.
3. Maintain consistent feature names where definitions genuinely match.
4. Document differences in units, currencies, geography, and operational definitions.
5. Avoid blindly merging incompatible observations.
6. Evaluate real and synthetic performance separately.
7. Report dataset-specific metrics.
8. Avoid presenting synthetic performance as real-world accuracy.

A shared feature pipeline may be developed only after feature compatibility and prediction-time availability have been verified.

---

## 12. Generated EDA Artifacts

### Real Olist

Location:
dataset/processed/eda/real_olist/

Generated artifacts:
- 01_order_status.png
- 02_delivery_duration_histogram.png
- 03_delivery_duration_boxplot.png
- 04_monthly_delivery_trend.png
- 05_feature_correlations.png
- EDA_REPORT.txt
- monthly_delivery_statistics.csv
- olist_eda_orders.csv
- spearman_correlations.csv

### Synthetic India

Location:
dataset/processed/eda/synthetic/

Generated artifacts:
- 01_delivery_duration_histogram.png
- 02_delivery_duration_boxplot.png
- 03_route_distribution.png
- 04_monthly_delivery_trend.png
- 05_feature_correlations.png
- EDA_REPORT.txt
- monthly_delivery_statistics.csv
- route_delivery_statistics.csv
- spearman_correlations.csv

---

## 13. Phase 6 Conclusion

Exploratory Data Analysis has been completed for both datasets.

Completed:
- Dataset dimensions and schema inspection.
- Missing-value analysis.
- Duplicate analysis.
- Target-duration analysis.
- Outlier investigation.
- Geographic analysis.
- Monthly delivery analysis.
- Feature correlation analysis.
- Route distribution analysis.
- EDA reports and visualizations.
- Initial feature compatibility and leakage considerations.

Important limitations have been documented, especially the difference between Olist carrier-handover duration and synthetic pickup-to-delivery duration.

Phase 6 - Exploratory Data Analysis: complete.

Phase 7 - Data Preprocessing: complete after independent validation of both processed datasets and verification of preprocessing artifacts.

Preprocessing anomaly policy:
- Preserve all 96,437 valid Olist delivery records and their original timestamp fields.
- Preserve the valid carrier-handover-to-customer-delivery target.
- Convert the 165 source-confirmed negative purchase-to-carrier feature values to missing values in the processed feature column.
- Do not treat these 165 feature anomalies as negative delivery-target records.
- Keep the 50,000-row synthetic dataset separately identifiable.

Next phase:
Phase 8 - Feature Engineering.
