from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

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

validation_path = ROOT / "ml/training/splits/real_olist/validation.csv"
model_path = ROOT / "ml/artifacts/phase10_selected/real_olist/hist_gradient_boosting_log_target.joblib"

validation = pd.read_csv(validation_path)
X = validation[FEATURES].apply(pd.to_numeric, errors="raise").astype("float64")

shap_frame = X.sample(n=120, random_state=43).sort_index().copy()
background = X.sample(n=40, random_state=44).sort_index().copy()

model = joblib.load(model_path)

def predict_hours(data):
    if isinstance(data, pd.DataFrame):
        frame = data.loc[:, FEATURES]
    else:
        frame = pd.DataFrame(data, columns=FEATURES)

    return np.asarray(model.predict(frame), dtype=float).reshape(-1)

background_array = background.to_numpy(dtype=np.float64)
shap_array = shap_frame.to_numpy(dtype=np.float64)

masker = shap.maskers.Independent(
    background_array,
    max_samples=len(background_array),
)

explainer = shap.Explainer(
    predict_hours,
    masker,
    algorithm="permutation",
    feature_names=FEATURES,
)

explanation = explainer(
    shap_array,
    max_evals=2 * len(FEATURES) + 1,
    silent=True,
)

values = np.asarray(explanation.values, dtype=float)
base = np.asarray(explanation.base_values, dtype=float).reshape(-1)
direct = predict_hours(shap_frame)
reconstructed = base + values.sum(axis=1)
errors = np.abs(reconstructed - direct)

print("=" * 85)
print("PHASE 13 SHAP RECONSTRUCTION DIAGNOSTIC")
print("=" * 85)

print("SHAP version:", shap.__version__)
print("Explanation values shape:", values.shape)
print("Base values shape:", base.shape)
print("Direct predictions shape:", direct.shape)

print("\nRECONSTRUCTION ERROR")
print("Maximum absolute error:", float(errors.max()))
print("Mean absolute error:", float(errors.mean()))
print("Median absolute error:", float(np.median(errors)))
print("90th percentile error:", float(np.quantile(errors, 0.90)))

print("\nPREDICTION SCALE")
print("Direct prediction minimum:", float(direct.min()))
print("Direct prediction maximum:", float(direct.max()))
print("Direct prediction mean:", float(direct.mean()))
print("Base value minimum:", float(base.min()))
print("Base value maximum:", float(base.max()))

print("\nFIRST 10 ROWS")
comparison = pd.DataFrame({
    "base_value": base,
    "sum_shap_values": values.sum(axis=1),
    "reconstructed_prediction": reconstructed,
    "direct_prediction": direct,
    "absolute_error": errors,
})

print(comparison.head(10).to_string(index=False))

print("\nSHAP VALUE CHECKS")
print("All SHAP values finite:", bool(np.isfinite(values).all()))
print("All base values finite:", bool(np.isfinite(base).all()))
print("All direct predictions finite:", bool(np.isfinite(direct).all()))

print("\nDIAGNOSTIC COMPLETED")
