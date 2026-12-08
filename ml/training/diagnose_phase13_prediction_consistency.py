from pathlib import Path
import numpy as np
import pandas as pd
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

validation = pd.read_csv(
    ROOT / "ml/training/splits/real_olist/validation.csv"
)

X = (
    validation[FEATURES]
    .apply(pd.to_numeric, errors="raise")
    .astype("float64")
)

sample = X.sample(n=120, random_state=43).sort_index().copy()

model = joblib.load(
    ROOT
    / "ml/artifacts/phase10_selected/real_olist/"
      "hist_gradient_boosting_log_target.joblib"
)

def predict_wrapper(data):
    if isinstance(data, pd.DataFrame):
        frame = data.loc[:, FEATURES]
    else:
        frame = pd.DataFrame(data, columns=FEATURES)

    return np.asarray(model.predict(frame), dtype=float)

print("=" * 85)
print("PHASE 13 PREDICTION CONSISTENCY DIAGNOSTIC")
print("=" * 85)

# 1. Repeated batch predictions
batch_1 = predict_wrapper(sample)
batch_2 = predict_wrapper(sample)

print("\n1. REPEATED BATCH PREDICTIONS")
print("Maximum difference:",
      float(np.max(np.abs(batch_1 - batch_2))))

# 2. DataFrame versus NumPy input
numpy_predictions = predict_wrapper(
    sample.to_numpy(dtype=np.float64)
)

print("\n2. DATAFRAME VERSUS NUMPY")
print("Maximum difference:",
      float(np.max(np.abs(batch_1 - numpy_predictions))))

# 3. Batch versus individual predictions
individual_predictions = np.array([
    predict_wrapper(sample.iloc[[i]])[0]
    for i in range(len(sample))
])

individual_errors = np.abs(batch_1 - individual_predictions)

print("\n3. BATCH VERSUS INDIVIDUAL")
print("Maximum difference:", float(individual_errors.max()))
print("Mean difference:", float(individual_errors.mean()))
print("Rows above 1e-10:", int((individual_errors > 1e-10).sum()))

# 4. Compare model.predict directly with wrapper
direct_model_predictions = np.asarray(
    model.predict(sample),
    dtype=float,
)

print("\n4. DIRECT MODEL VERSUS WRAPPER")
print("Maximum difference:",
      float(np.max(np.abs(direct_model_predictions - batch_1))))

# 5. Inspect the rows with largest batch/individual differences
worst = np.argsort(individual_errors)[-10:][::-1]

print("\n5. LARGEST BATCH/INDIVIDUAL DIFFERENCES")
for i in worst:
    print(
        "Validation row:", int(sample.index[i]),
        "| batch:", float(batch_1[i]),
        "| individual:", float(individual_predictions[i]),
        "| difference:", float(individual_errors[i]),
    )

# 6. Check feature order and data integrity
print("\n6. INPUT CHECKS")
print("Feature order correct:", list(sample.columns) == FEATURES)
print("All columns float64:",
      all(dtype == np.dtype("float64") for dtype in sample.dtypes))
print("Missing feature values:", int(sample.isna().sum().sum()))
print("Infinite feature values:",
      int(np.isinf(sample.to_numpy()).sum()))

print("\nDIAGNOSTIC COMPLETED")
print("No model artifacts modified.")
print("No dataset files modified.")
print("No test partition accessed.")
