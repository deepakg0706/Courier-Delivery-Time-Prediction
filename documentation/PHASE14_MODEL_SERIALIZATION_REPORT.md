# Phase 14 — Model Serialization Report

## 1. Phase overview

Phase 14 serialized the calibrated machine-learning models into versioned Joblib deployment bundles. Each bundle contains the fitted estimator and its deployment metadata.

- Model version: `1.0.0`
- Serialization format: Joblib
- Deployment location: `ml/artifacts/phase14_serialized/v1.0.0/`
- Prediction target: `actual_delivery_hours`
- Prediction scenario: pickup / carrier handover
- Feature count: 10

## 2. Serialized model artifacts

### real_olist

- Model bundle: `ml\artifacts\phase14_serialized\v1.0.0\real_olist\model_bundle.joblib`
- Metadata: `ml\artifacts\phase14_serialized\v1.0.0\real_olist\model_metadata.json`
- Bundle size: 379375 bytes
- Bundle SHA-256: `88a2323aa5b67a72028318ab90adf6ce0b63e15458b133e909f6e5cade96ddb0`
- Metadata SHA-256: `d854ccee90031125a118fe87bab214735673cf01d17fc76972d3d582969edd3a`
- Source artifact SHA-256: `bb88eda9135b3ace82092c76bf3b4d96e7aa736815fcf99aedaaf7eb30f7c657`
- Conformal quantile: 399.6668351807 hours
- Feature count: 10
- Algorithm: HistGradientBoostingRegressor
- Target: `actual_delivery_hours`

Verification results:

- Bundle hash: PASSED
- Metadata hash: PASSED
- Original source artifact integrity: PASSED
- Feature ordering: PASSED
- Metadata consistency: PASSED
- Prediction smoke test: PASSED
- Prediction interval boundaries: PASSED

### synthetic_india

- Model bundle: `ml\artifacts\phase14_serialized\v1.0.0\synthetic_india\model_bundle.joblib`
- Metadata: `ml\artifacts\phase14_serialized\v1.0.0\synthetic_india\model_metadata.json`
- Bundle size: 378063 bytes
- Bundle SHA-256: `6c606680b642ee26334f5cca8e012b98e4f8d437972dda8616947cd8d7951f6c`
- Metadata SHA-256: `eb5e578ffa6ba9c1643b19539a2c9692ee4aefbb072248a264adf630baa8ea82`
- Source artifact SHA-256: `0fa5c6ec9541f48f48a692019eaf308cb05b9d3c30adb083adb599bf7e85a8a6`
- Conformal quantile: 38.7377689327 hours
- Feature count: 10
- Algorithm: HistGradientBoostingRegressor
- Target: `actual_delivery_hours`

Verification results:

- Bundle hash: PASSED
- Metadata hash: PASSED
- Original source artifact integrity: PASSED
- Feature ordering: PASSED
- Metadata consistency: PASSED
- Prediction smoke test: PASSED
- Prediction interval boundaries: PASSED

## 3. Shared feature order

```text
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
```

## 4. Data isolation and integrity

- Independent test partition accessed during serialization: NO
- Calibration data accessed during independent bundle verification: NO
- Original Phase 10 selected artifacts modified: NO
- Original Phase 12 calibrated artifacts modified: NO
- Source artifact hashes independently verified: YES

## 5. Important model limitations

- Real Olist represents Brazilian carrier-to-customer transit duration, not a verified warehouse-pickup-to-delivery duration.
- Synthetic India represents simulated courier data and does not establish real-world Indian courier accuracy.
- The conformal intervals target nominal 90% calibration coverage; future coverage is not guaranteed, particularly under temporal drift.
- The Olist interval is very wide because its calibration quantile is approximately 399.67 hours.

## 6. Deployment readiness

Both versioned model bundles passed independent integrity, metadata, feature-order, prediction, and interval smoke tests.

The serialized models are ready to be loaded by the local FastAPI backend. This does not yet mean the complete application has been integrated or deployed.

## 7. Phase 14 result

**PHASE 14 — MODEL SERIALIZATION: PASSED**

Finalized UTC: 2026-12-07T07:34:32.780754+00:00
