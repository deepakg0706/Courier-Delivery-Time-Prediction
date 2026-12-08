# COURIER DELIVERY TIME PREDICTION
# MACHINE LEARNING DESIGN DOCUMENT

Version: 1.0
Project Phase: ML Planning
Target: Delivery Duration Regression

---

# 1. ML PROJECT OVERVIEW

The machine learning component estimates
the time required to deliver courier shipments.

The model uses shipment information and
historical delivery patterns.

The output is predicted delivery duration
in hours.

---

# 2. MACHINE LEARNING OBJECTIVE

Primary objective:

Predict actual courier delivery duration.

Target variable:

actual_delivery_hours

Target calculation:

actual_delivery_hours =
actual_delivery_datetime - pickup_datetime

The duration must be converted into hours.

Only completed and valid delivery records
should be used as supervised training labels.

---

# 3. DATASET STRATEGY

Two datasets will be maintained separately.

## 3.1 Real Dataset

Contains genuine historical delivery records.

Requirements:

- Document source.
- Verify permission for use.
- Preserve original data.
- Document data limitations.
- Check feature availability.
- Identify missing values.
- Validate target values.

## 3.2 Synthetic Dataset

Contains artificially generated records.

Purpose:

- Development.
- Pipeline testing.
- Application integration.
- Demonstration.
- Experimentation.

Synthetic records must be labelled clearly.

Synthetic model performance must not be
presented as real-world performance.

---

# 4. INITIAL DATASET FEATURES

Potential input columns:

| Feature | Description |
|---|---|
| pickup_city | Shipment pickup city |
| destination_city | Shipment destination city |
| courier_type | Standard or Express |
| pickup_datetime | Pickup date and time |
| distance_km | Estimated route distance |
| actual_delivery_datetime | Actual delivery timestamp |
| actual_delivery_hours | Target duration |

Additional engineered features:

- pickup_day_of_week
- pickup_hour
- pickup_month
- is_weekend
- historical_route_delivery_time
- historical_courier_performance

Historical aggregate features must be calculated
using information available before the prediction.

---

# 5. DATA LEAKAGE PREVENTION

Data leakage must be prevented.

The following information is not available
at prediction time and must not be used
as an ordinary prediction input:

- actual_delivery_datetime
- actual_delivery_hours
- post-delivery status
- future delivery events
- future route statistics

Historical route and courier features must use
only records available before the prediction time.

Related shipments must not leak between
training and test datasets.

---

# 6. EXPLORATORY DATA ANALYSIS

EDA will investigate:

- Dataset size.
- Data types.
- Missing values.
- Duplicate records.
- Delivery duration distribution.
- Distance distribution.
- Courier category distribution.
- Pickup city distribution.
- Destination city distribution.
- Delivery time by courier type.
- Delivery time by route.
- Outliers.
- Correlations.
- Temporal trends.

Visualizations may include:

- Histograms.
- Box plots.
- Bar charts.
- Scatter plots.
- Correlation heatmaps.
- Time-based plots.

---

# 7. DATA PREPROCESSING

Preprocessing operations may include:

- Missing-value handling.
- Duplicate removal.
- Invalid date correction or removal.
- Negative duration checks.
- Invalid distance checks.
- Category normalization.
- City name normalization.
- Outlier investigation.
- Feature encoding.
- Numeric feature scaling when needed.

All preprocessing must be reproducible.

Preprocessing must be fitted using training data
only and applied consistently to validation,
test and application prediction data.

---

# 8. FEATURE ENGINEERING

Initial engineered features:

## Date and Time

- pickup_day_of_week
- pickup_hour
- pickup_month
- is_weekend

## Location

- pickup_city
- destination_city
- distance_km

## Courier

- courier_type
- historical_courier_performance

## Route

- historical_route_delivery_time

Feature selection will depend on
availability and reliability of the data.

---

# 9. TRAINING AND VALIDATION STRATEGY

The dataset will be separated into:

1. Training dataset.
2. Validation dataset.
3. Independent test dataset.

A suitable initial split may be:

- Training: 70%
- Validation: 15%
- Testing: 15%

The split strategy will be finalized after
examining dataset size and temporal coverage.

Where timestamps are available,
temporal validation should be considered.

Related records should be grouped appropriately
to prevent leakage.

---

# 10. REGRESSION ALGORITHMS

The following algorithms will be compared.

## 10.1 Linear Regression

Purpose:

Provides a simple baseline model.

## 10.2 Decision Tree Regressor

Purpose:

Captures nonlinear relationships.

## 10.3 Random Forest Regressor

Purpose:

Combines multiple decision trees to improve
prediction robustness.

## 10.4 Gradient Boosting Regressor

Purpose:

Builds sequential models to reduce prediction errors.

## 10.5 XGBoost Regressor

Purpose:

Uses gradient boosting with optimized
tree-based learning.

All algorithms must use consistent
evaluation data and comparable metrics.

---

# 11. MODEL EVALUATION

Evaluation metrics:

## Mean Absolute Error (MAE)

Measures average absolute prediction error.

## Root Mean Squared Error (RMSE)

Penalizes larger prediction errors more strongly.

## R-squared (R2)

Measures explained variance relative to
a baseline mean prediction.

Additional analysis:

- Training performance.
- Validation performance.
- Test performance.
- Residual analysis.
- Error by courier category.
- Error by route.
- Error by delivery duration range.

The final model must be selected using
validation performance and generalization.

The independent test set must not be used
repeatedly for model selection.

---

# 12. PREDICTION INTERVALS

The application will provide uncertainty
around predicted delivery duration.

A possible method is conformal prediction.

Example output:

- Predicted duration: 30 hours.
- Lower interval: 24 hours.
- Upper interval: 38 hours.
- Nominal coverage: 90%.

These values are illustrative only.

The interval calibration process must use
appropriate calibration data.

Coverage must be evaluated on independent
test data.

A prediction interval is not a guarantee
of delivery time or a guaranteed probability
for an individual shipment.

---

# 13. MODEL SELECTION

The final model will be selected by considering:

- Validation MAE.
- Validation RMSE.
- Validation R2.
- Test performance.
- Generalization.
- Error distribution.
- Prediction interval coverage.
- Prediction execution cost.

A more complex model will not automatically
be selected over a simpler model.

---

# 14. MODEL SERIALIZATION

The selected model pipeline will be saved
using Joblib.

The saved artifact should include:

- Preprocessing pipeline.
- Feature transformation.
- Trained regression estimator.
- Required prediction metadata.

Model metadata should record:

- Model version.
- Algorithm.
- Training dataset reference.
- Training date.
- Feature list.
- Hyperparameters.
- Evaluation metrics.
- Dependency versions.

Artifacts will be stored under:

ml/artifacts/

---

# 15. MODEL INFERENCE

The backend prediction service will:

1. Receive validated shipment information.
2. Prepare model input features.
3. Load the saved preprocessing pipeline.
4. Generate a delivery duration prediction.
5. Calculate expected delivery datetime.
6. Calculate prediction interval.
7. Return prediction metadata.

The same preprocessing used during training
must be used during inference.

---

# 16. EXPECTED DELIVERY DATE

Expected delivery datetime:

pickup_datetime + predicted_delivery_hours

The calculation must use consistent
date and timezone handling.

The system initially predicts elapsed hours.

It does not automatically understand
business-day calendars, holidays or courier
operating schedules unless those features
are explicitly introduced and trained.

---

# 17. MODEL MONITORING

The application should record:

- Model version.
- Prediction time.
- Predicted duration.
- Actual duration when available.
- Prediction error.
- Courier category.
- Relevant evaluation information.

Monitoring can identify:

- Increasing prediction error.
- Changes in delivery patterns.
- Data distribution changes.
- Model degradation.

Model retraining must be based on
documented evaluation rather than
automatic replacement without validation.

---

# 18. ML TESTING

Tests must cover:

- Dataset validation.
- Preprocessing consistency.
- Feature availability.
- Leakage prevention.
- Model training.
- Model serialization.
- Model loading.
- Prediction output type.
- Non-negative duration output.
- Prediction interval boundaries.
- Prediction interval coverage.
- Unseen input records.

---

# 19. PROPOSED ML DIRECTORY STRUCTURE

ml/
    data/
    preprocessing/
    features/
    training/
    evaluation/
    prediction/
    artifacts/

dataset/
    raw/
        real/
        synthetic/
    processed/

notebooks/

The exact implementation files will be
created during the ML development phases.

---

# 20. ML ACCEPTANCE CRITERIA

The ML component is accepted when:

1. Dataset sources are documented.
2. Real and synthetic data are separated.
3. Data validation is implemented.
4. EDA is completed.
5. Feature engineering is reproducible.
6. Leakage prevention is tested.
7. Multiple regression algorithms are trained.
8. Models are compared consistently.
9. The final model is evaluated on unseen data.
10. Prediction intervals are calibrated.
11. Prediction interval coverage is evaluated.
12. The model pipeline is serialized.
13. The saved artifact loads successfully.
14. Backend inference produces valid outputs.
15. Model versions can be identified.

---

# 21. DOCUMENT CONTROL

Project:
Courier Delivery Time Prediction

Document:
ML_DESIGN.md

Version:
1.0

Status:
Initial Machine Learning Design

Target:
actual_delivery_hours

Algorithms:
Regression Models

---

END OF ML DESIGN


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
