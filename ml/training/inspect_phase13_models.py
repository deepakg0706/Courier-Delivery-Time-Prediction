from pathlib import Path
import json
import joblib
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

MODEL_PATHS = {
    "real_olist_selected": ROOT / "ml/artifacts/phase10_selected/real_olist/hist_gradient_boosting_log_target.joblib",
    "synthetic_india_selected": ROOT / "ml/artifacts/phase10_selected/synthetic_india/hist_gradient_boosting.joblib",
    "real_olist_calibrated": ROOT / "ml/artifacts/phase12_calibrated/real_olist/calibration_model.joblib",
    "synthetic_india_calibrated": ROOT / "ml/artifacts/phase12_calibrated/synthetic_india/calibration_model.joblib",
}

def inspect_estimator(estimator, indent="  "):
    print(indent + "Type:", type(estimator).__name__)

    if hasattr(estimator, "steps"):
        for name, step in estimator.steps:
            print(indent + f"Step [{name}]:")
            inspect_estimator(step, indent + "    ")

    elif hasattr(estimator, "regressor_"):
        print(indent + "Target transformation:", estimator.transformer)
        print(indent + "Fitted underlying regressor:")
        inspect_estimator(estimator.regressor_, indent + "    ")

    elif hasattr(estimator, "named_steps"):
        for name, step in estimator.named_steps.items():
            print(indent + f"Step [{name}]:")
            inspect_estimator(step, indent + "    ")

    if hasattr(estimator, "feature_importances_"):
        print(indent + "Feature importance available: YES")
        print(indent + "Importance count:", len(estimator.feature_importances_))
    else:
        print(indent + "Feature importance available: NO")

print("=" * 90)
print("PHASE 13 - MODEL ARTIFACT INSPECTION")
print("=" * 90)

for name, path in MODEL_PATHS.items():
    print(f"\n{name}")
    print("-" * 80)
    print("Path:", path)
    print("Exists:", path.is_file())

    if not path.is_file():
        raise FileNotFoundError(path)

    model = joblib.load(path)
    inspect_estimator(model)

print("\n" + "=" * 90)
print("FEATURE DATASET SCHEMAS")
print("=" * 90)

feature_files = {
    "real_olist": ROOT / "dataset/processed/features/real_olist_features.csv",
    "synthetic_india": ROOT / "dataset/processed/features/synthetic_india_features.csv",
}

for name, path in feature_files.items():
    print(f"\n{name}")
    print("-" * 80)

    if not path.is_file():
        raise FileNotFoundError(path)

    columns = pd.read_csv(path, nrows=0).columns.tolist()
    print("File:", path.name)
    print("Column count:", len(columns))
    print("Columns:", columns)

print("\n" + "=" * 90)
print("EXISTING PHASE 13 RELATED SCRIPTS")
print("=" * 90)

for path in sorted((ROOT / "ml").rglob("*.py")):
    if any(term in path.name.lower() for term in ("shap", "explain", "importance")):
        print(path.relative_to(ROOT))

print("\nMODEL INSPECTION COMPLETED")
