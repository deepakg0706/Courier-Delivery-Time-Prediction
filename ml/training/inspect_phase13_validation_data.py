from pathlib import Path
import json
import joblib

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

print("=" * 90)
print("PHASE 13 - VALIDATION DATA DISCOVERY")
print("=" * 90)

# 1. Inspect selected model feature metadata.
models = {
    "real_olist": ROOT / "ml/artifacts/phase10_selected/real_olist/hist_gradient_boosting_log_target.joblib",
    "synthetic_india": ROOT / "ml/artifacts/phase10_selected/synthetic_india/hist_gradient_boosting.joblib",
}

for name, path in models.items():
    model = joblib.load(path)
    print(f"\n{name} model feature metadata")

    if hasattr(model, "feature_names_in_"):
        print("Feature names:", list(model.feature_names_in_))
    elif hasattr(model, "regressor_") and hasattr(model.regressor_, "feature_names_in_"):
        print("Feature names:", list(model.regressor_.feature_names_in_))
    else:
        print("Feature names not stored at top level.")

    pipeline = model.regressor_ if hasattr(model, "regressor_") else model
    if hasattr(pipeline, "named_steps"):
        imputer = pipeline.named_steps.get("imputer")
        if imputer is not None and hasattr(imputer, "feature_names_in_"):
            print("Imputer input features:", list(imputer.feature_names_in_))

# 2. List Phase 9 and Phase 10 CSV/JSON files.
search_dirs = [
    ROOT / "ml/training/results/phase9",
    ROOT / "ml/training/results/phase10",
    ROOT / "dataset/processed",
]

for directory in search_dirs:
    print(f"\n{'=' * 90}")
    print("DIRECTORY:", directory)
    print("=" * 90)

    if not directory.exists():
        print("Directory does not exist.")
        continue

    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in (".csv", ".json"):
            print(f"{path.relative_to(ROOT)} | {path.stat().st_size:,} bytes")

# 3. Read phase 9/10 JSON manifests for split references.
manifest_dirs = [
    ROOT / "ml/training/results/phase9",
    ROOT / "ml/training/results/phase10",
]

for directory in manifest_dirs:
    if not directory.exists():
        continue

    for path in sorted(directory.rglob("*.json")):
        if "manifest" not in path.name.lower():
            continue

        print(f"\nMANIFEST: {path.relative_to(ROOT)}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            print(json.dumps(data, indent=2)[:10000])
        except Exception as exc:
            print("Could not parse:", exc)

print("\nVALIDATION DATA DISCOVERY COMPLETED")
