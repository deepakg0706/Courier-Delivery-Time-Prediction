from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
import scipy

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

ARTIFACT_DIRS = [
    ROOT / "ml/artifacts/phase10_selected",
    ROOT / "ml/artifacts/phase12_calibrated",
]

MANIFEST_PATH = (
    ROOT / "ml/training/results/phase12/phase12_calibration_manifest.json"
)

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


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_object(obj, level=0):
    prefix = "  " * level

    print(prefix + "Class:", type(obj).__module__ + "." + type(obj).__name__)

    feature_names = getattr(obj, "feature_names_in_", None)
    if feature_names is not None:
        print(prefix + "Feature names:", list(feature_names))
        print(prefix + "Feature order matches:", list(feature_names) == FEATURES)

    feature_count = getattr(obj, "n_features_in_", None)
    if feature_count is not None:
        print(prefix + "Input feature count:", feature_count)

    if hasattr(obj, "regressor_"):
        print(prefix + "Nested fitted regressor:")
        inspect_object(obj.regressor_, level + 1)

    if hasattr(obj, "named_steps"):
        for name, step in obj.named_steps.items():
            print(prefix + f"Pipeline step [{name}]:")
            inspect_object(step, level + 1)


def main():
    print("=" * 85)
    print("PHASE 14.2 — MODEL ARTIFACT INSPECTION")
    print("=" * 85)

    print("\nDEPENDENCY VERSIONS")
    print("Python:", __import__("sys").version)
    print("Joblib:", joblib.__version__)
    print("Scikit-learn:", sklearn.__version__)
    print("NumPy:", np.__version__)
    print("Pandas:", pd.__version__)
    print("SciPy:", scipy.__version__)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    for directory in ARTIFACT_DIRS:
        print("\n" + "=" * 85)
        print("DIRECTORY:", directory)

        files = sorted(directory.rglob("*.joblib"))

        if not files:
            raise FileNotFoundError(f"No Joblib artifacts found in {directory}")

        for path in files:
            print("\nARTIFACT:", path.relative_to(ROOT))
            print("Size bytes:", path.stat().st_size)
            print("SHA256:", sha256(path))

            model = joblib.load(path)
            inspect_object(model)

            print("Artifact load: PASSED")

    print("\n" + "=" * 85)
    print("CALIBRATION METADATA")
    print("=" * 85)

    for dataset, details in manifest["models"].items():
        print("\nDataset:", dataset)
        print("Artifact:", details["calibration_model_artifact"])
        print("Target transformation:", details["target_transformation"])
        print("Target coverage:", details["target_coverage"])
        print("Conformal q90 hours:", details["absolute_error_quantile_hours"])
        print("Calibration records:", details["calibration_records"])
        print("Saved model smoke test:", details["saved_model_smoke_test"])

        if not np.isfinite(details["absolute_error_quantile_hours"]):
            raise ValueError(f"Invalid quantile for {dataset}")

        if details["absolute_error_quantile_hours"] <= 0:
            raise ValueError(f"Non-positive quantile for {dataset}")

    print("\n" + "=" * 85)
    print("SERIALIZATION REQUIREMENTS FROM ML_DESIGN.md")
    print("=" * 85)

    design = ROOT / "documentation/ML_DESIGN.md"
    lines = design.read_text(encoding="utf-8").splitlines()

    start = next(
        i for i, line in enumerate(lines)
        if line.strip() == "# 14. MODEL SERIALIZATION"
    )

    for line in lines[start:start + 28]:
        print(line)

    print("\nPHASE 14.2 INSPECTION COMPLETED")
    print("No model artifacts modified: YES")


if __name__ == "__main__":
    main()
