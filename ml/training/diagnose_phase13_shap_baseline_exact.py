from pathlib import Path
import numpy as np
import pandas as pd
import shap
import joblib
import time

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

validation = pd.read_csv(
    ROOT / "ml/training/splits/real_olist/validation.csv"
)

X = (
    validation[FEATURES]
    .apply(pd.to_numeric, errors="raise")
    .astype("float64")
)

sample = X.sample(n=5, random_state=43).sort_index().copy()
background = X.sample(n=40, random_state=44).sort_index().copy()

model = joblib.load(
    ROOT
    / "ml/artifacts/phase10_selected/real_olist/"
      "hist_gradient_boosting_log_target.joblib"
)

def predict_hours(data):
    if isinstance(data, pd.DataFrame):
        frame = data.loc[:, FEATURES]
    else:
        frame = pd.DataFrame(data, columns=FEATURES)

    return np.asarray(model.predict(frame), dtype=float)

background_array = background.to_numpy(dtype=np.float64)
sample_array = sample.to_numpy(dtype=np.float64)

background_predictions = predict_hours(background)
expected_baseline = float(background_predictions.mean())
direct_predictions = predict_hours(sample)

print("=" * 85)
print("PHASE 13 SHAP BASELINE AND EXACT EXPLAINER DIAGNOSTIC")
print("=" * 85)
print("SHAP version:", shap.__version__)
print("Explanation rows:", len(sample))
print("Background rows:", len(background))
print("Manual background prediction mean:", expected_baseline)

masker = shap.maskers.Independent(
    background_array,
    max_samples=len(background_array),
)

# First: permutation explainer
print("\n1. PERMUTATION EXPLAINER")

permutation_explainer = shap.Explainer(
    predict_hours,
    masker,
    algorithm="permutation",
    feature_names=FEATURES,
    seed=42,
)

permutation_values = permutation_explainer(
    sample_array,
    max_evals=201,
    silent=True,
)

perm_base = np.asarray(
    permutation_values.base_values,
    dtype=float,
).reshape(-1)

perm_shap = np.asarray(permutation_values.values, dtype=float)
perm_reconstructed = perm_base + perm_shap.sum(axis=1)
perm_errors = np.abs(perm_reconstructed - direct_predictions)

print("SHAP baseline values:", perm_base)
print("Maximum baseline difference from manual mean:",
      float(np.max(np.abs(perm_base - expected_baseline))))
print("Maximum reconstruction error:", float(perm_errors.max()))
print("Mean reconstruction error:", float(perm_errors.mean()))

# Second: exact explainer
print("\n2. EXACT EXPLAINER")
print("Starting exact calculation...")

started = time.perf_counter()

try:
    exact_explainer = shap.Explainer(
        predict_hours,
        masker,
        algorithm="exact",
        feature_names=FEATURES,
    )

    exact_values = exact_explainer(sample_array)

    elapsed = time.perf_counter() - started

    exact_base = np.asarray(
        exact_values.base_values,
        dtype=float,
    ).reshape(-1)

    exact_shap = np.asarray(exact_values.values, dtype=float)
    exact_reconstructed = exact_base + exact_shap.sum(axis=1)
    exact_errors = np.abs(exact_reconstructed - direct_predictions)

    print("Exact calculation seconds:", round(elapsed, 2))
    print("Exact baseline values:", exact_base)
    print("Maximum baseline difference from manual mean:",
          float(np.max(np.abs(exact_base - expected_baseline))))
    print("Maximum reconstruction error:", float(exact_errors.max()))
    print("Mean reconstruction error:", float(exact_errors.mean()))

    print("\nEXACT ROW-BY-ROW RESULTS")
    for i in range(len(sample)):
        print(
            "Validation row:", int(sample.index[i]),
            "| baseline:", round(float(exact_base[i]), 8),
            "| SHAP sum:", round(float(exact_shap[i].sum()), 8),
            "| reconstructed:", round(float(exact_reconstructed[i]), 8),
            "| direct:", round(float(direct_predictions[i]), 8),
            "| error:", round(float(exact_errors[i]), 10),
        )

except Exception as exc:
    print("EXACT EXPLAINER FAILED")
    print(type(exc).__name__ + ":", str(exc))

print("\nDIAGNOSTIC COMPLETED")
print("No model artifacts modified.")
print("No dataset files modified.")
print("No test partition accessed.")
