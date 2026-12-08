from pathlib import Path
import json
import joblib

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

artifacts = {
    "real_olist": (
        ROOT / "ml" / "artifacts" / "phase10_selected"
        / "real_olist" / "hist_gradient_boosting_log_target.joblib"
    ),
    "synthetic_india": (
        ROOT / "ml" / "artifacts" / "phase10_selected"
        / "synthetic_india" / "hist_gradient_boosting.joblib"
    ),
}

source_files = [
    ROOT / "ml" / "training" / "train_candidate_models.py",
    ROOT / "ml" / "training" / "train_phase10_log_target.py",
]

print("=" * 85)
print("PHASE 12 - SELECTED MODEL PIPELINE INSPECTION")
print("=" * 85)

for dataset, path in artifacts.items():
    print("\n" + "=" * 85)
    print(dataset.upper())
    print("Artifact:", path)

    if not path.exists():
        raise FileNotFoundError(path)

    model = joblib.load(path)

    print("Object type:", type(model).__name__)
    print("Module:", type(model).__module__)

    if hasattr(model, "get_params"):
        params = model.get_params(deep=True)

        print("\nImportant model parameters:")
        for key, value in params.items():
            if any(word in key.lower() for word in [
                "learning_rate",
                "max_iter",
                "max_leaf_nodes",
                "max_depth",
                "min_samples",
                "l2_regularization",
                "loss",
                "random_state",
                "func",
                "inverse_func",
            ]):
                print(f"  {key}: {value}")

    if hasattr(model, "steps"):
        print("\nPipeline steps:")
        for name, step in model.steps:
            print(f"  {name}: {type(step).__name__}")

    if hasattr(model, "regressor_"):
        print("\nTransformed target regressor:")
        print("  Function:", model.func)
        print("  Inverse function:", model.inverse_func)
        print("  Underlying regressor:", type(model.regressor_).__name__)

        regressor = model.regressor_

        if hasattr(regressor, "steps"):
            print("  Inner pipeline:")
            for name, step in regressor.steps:
                print(f"    {name}: {type(step).__name__}")

print("\n" + "=" * 85)
print("TRAINING SOURCE FILE INSPECTION")
print("=" * 85)

for path in source_files:
    print("\nFILE:", path)

    if not path.exists():
        print("NOT FOUND")
        continue

    text = path.read_text(encoding="utf-8-sig")

    print("Bytes:", path.stat().st_size)
    print("Contains HistGradientBoosting:", "HistGradientBoosting" in text)
    print("Contains SimpleImputer:", "SimpleImputer" in text)
    print("Contains log1p:", "log1p" in text)
    print("Contains FEATURE_COLUMNS:", "FEATURE_COLUMNS" in text)

    # Print relevant model/pipeline configuration lines.
    for number, line in enumerate(text.splitlines(), start=1):
        if any(term in line for term in [
            "HistGradientBoostingRegressor",
            "SimpleImputer",
            "TransformedTargetRegressor",
            "FEATURE_COLUMNS",
            "random_state",
            "max_iter",
            "max_leaf_nodes",
            "learning_rate",
            "l2_regularization",
            "Pipeline(",
        ]):
            print(f"{number}: {line.strip()}")

print("\n" + "=" * 85)
print("MODEL PIPELINE INSPECTION COMPLETED")
print("Model artifacts modified: NO")
print("Training data modified: NO")
print("Models retrained: NO")
print("Test data accessed: NO")
