from pathlib import Path
import time
import numpy as np
import pandas as pd
import shap
import joblib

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

VALIDATION = ROOT / "ml/training/splits/real_olist/validation.csv"

MODEL_PATH = (
    ROOT
    / "ml/artifacts/phase10_selected/real_olist/"
      "hist_gradient_boosting_log_target.joblib"
)

validation = pd.read_csv(VALIDATION)

X = (
    validation[FEATURES]
    .apply(pd.to_numeric, errors="raise")
    .astype("float64")
)

shap_frame = X.sample(
    n=120,
    random_state=43,
).sort_index().copy()

background = X.sample(
    n=40,
    random_state=44,
).sort_index().copy()

model = joblib.load(MODEL_PATH)

def predict_hours(data):
    if isinstance(data, pd.DataFrame):
        frame = data.loc[:, FEATURES]
    else:
        frame = pd.DataFrame(data, columns=FEATURES)

    return np.asarray(model.predict(frame), dtype=float)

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
    seed=42,
)

direct = predict_hours(shap_frame)

print("=" * 85)
print("PHASE 13 SHAP EVALUATION BUDGET EXPERIMENT")
print("=" * 85)
print("SHAP version:", shap.__version__)
print("Validation rows:", len(validation))
print("Explanation rows:", len(shap_frame))
print("Background rows:", len(background))
print("Direct prediction range:",
      float(direct.min()), "to", float(direct.max()))

for budget in [21, 101, 201]:
    print("\n" + "-" * 85)
    print("MAX EVALUATIONS:", budget)

    started = time.perf_counter()

    explanation = explainer(
        shap_array,
        max_evals=budget,
        silent=True,
    )

    elapsed = time.perf_counter() - started

    values = np.asarray(explanation.values, dtype=float)
    base = np.asarray(explanation.base_values, dtype=float).reshape(-1)

    reconstructed = base + values.sum(axis=1)
    errors = np.abs(reconstructed - direct)

    print("Elapsed seconds:", round(elapsed, 2))
    print("Maximum reconstruction error:", float(errors.max()))
    print("Mean reconstruction error:", float(errors.mean()))
    print("Median reconstruction error:", float(np.median(errors)))
    print("90th percentile reconstruction error:",
          float(np.quantile(errors, 0.90)))
    print("Rows above 0.001 hours:",
          int((errors > 0.001).sum()))
    print("Rows above 0.1 hours:",
          int((errors > 0.1).sum()))

    worst = np.argsort(errors)[-5:][::-1]

    print("\nFive largest discrepancies:")
    for index in worst:
        print(
            "Validation row:", int(shap_frame.index[index]),
            "| reconstructed:", round(float(reconstructed[index]), 6),
            "| direct:", round(float(direct[index]), 6),
            "| error:", round(float(errors[index]), 6),
        )

print("\nEXPERIMENT COMPLETED")
print("No model or dataset artifacts modified.")
print("No test partition accessed.")
