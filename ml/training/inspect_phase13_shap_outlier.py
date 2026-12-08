from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
FILE = ROOT / "ml/training/results/phase13/real_olist_shap_sample_values.csv"

BASE_VALUE = 146.6127750621176

if not FILE.is_file():
    raise FileNotFoundError(
        f"Expected SHAP sample file was not created: {FILE}"
    )

data = pd.read_csv(FILE)

feature_columns = [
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

shap_columns = [f"shap_{name}" for name in feature_columns]

required = (
    feature_columns
    + shap_columns
    + ["predicted_delivery_hours", "actual_delivery_hours"]
)

missing = [name for name in required if name not in data.columns]
if missing:
    raise ValueError(f"Missing expected columns: {missing}")

data["reconstructed_prediction"] = (
    BASE_VALUE + data[shap_columns].sum(axis=1)
)

data["absolute_reconstruction_error"] = (
    data["reconstructed_prediction"]
    - data["predicted_delivery_hours"]
).abs()

print("=" * 85)
print("PHASE 13 SHAP OUTLIER INSPECTION")
print("=" * 85)

print("Saved SHAP rows:", len(data))
print(
    "Rows with error above 0.001 hours:",
    int((data["absolute_reconstruction_error"] > 0.001).sum())
)

outliers = data.loc[
    data["absolute_reconstruction_error"] > 0.001
].copy()

if outliers.empty:
    print("No outlier found in the saved SHAP output.")
else:
    print("\nOUTLIER SUMMARY")
    print(
        outliers[
            [
                "validation_row_index",
                "predicted_delivery_hours",
                "reconstructed_prediction",
                "absolute_reconstruction_error",
                "actual_delivery_hours",
            ]
        ].to_string(index=False)
    )

    for _, row in outliers.iterrows():
        print("\n" + "-" * 85)
        print("VALIDATION ROW:", row["validation_row_index"])
        print("FEATURE VALUES AND SHAP CONTRIBUTIONS")

        details = pd.DataFrame({
            "feature": feature_columns,
            "feature_value": [row[name] for name in feature_columns],
            "shap_value_hours": [row[name] for name in shap_columns],
        })

        print(details.to_string(index=False))
        print(
            "Missing feature values:",
            details.loc[
                details["feature_value"].isna(), "feature"
            ].tolist()
        )

print("\nINSPECTION COMPLETED")
