from pathlib import Path
import json

import joblib
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

MODELS = {
    "real_olist": ROOT / "ml/artifacts/phase10_selected/real_olist/hist_gradient_boosting_log_target.joblib",
    "synthetic_india": ROOT / "ml/artifacts/phase10_selected/synthetic_india/hist_gradient_boosting.joblib",
}

REPORT_DIRS = [
    ROOT / "ml/training/results/phase9",
    ROOT / "ml/training/results/phase10",
    ROOT / "ml/training/results/phase13",
]

def print_model_details(name, path):
    print("\n" + "=" * 90)
    print("SELECTED MODEL:", name.upper())
    print("=" * 90)

    assert path.is_file(), f"Selected model missing: {path}"

    model = joblib.load(path)

    print("Artifact:", path.relative_to(ROOT))
    print("Model class:", type(model).__name__)

    if hasattr(model, "get_params"):
        params = model.get_params(deep=True)

        print("\nMODEL PARAMETERS")
        for key, value in sorted(params.items()):
            print(f"{key}: {value}")

    if hasattr(model, "named_steps"):
        print("\nPIPELINE STEPS")
        for step_name, step in model.named_steps.items():
            print(f"{step_name}: {type(step).__name__}")

            if hasattr(step, "get_params"):
                params = step.get_params(deep=False)
                for key, value in sorted(params.items()):
                    print(f"    {key}: {value}")

    if hasattr(model, "regressor_"):
        print("\nTRANSFORMED TARGET REGRESSOR")
        print("Regressor:", type(model.regressor_).__name__)
        print("Transformer:", type(model.transformer_).__name__)

        if hasattr(model.regressor_, "get_params"):
            print("Regressor parameters:")
            for key, value in sorted(
                model.regressor_.get_params(deep=False).items()
            ):
                print(f"    {key}: {value}")

    print("\nMODEL INSPECTION: PASSED")

def inspect_report(path):
    print("\n" + "-" * 85)
    print("REPORT:", path.relative_to(ROOT))

    try:
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            print(json.dumps(data, indent=2, default=str)[:12000])

        elif path.suffix.lower() == ".csv":
            frame = pd.read_csv(path)

            print("Rows:", len(frame))
            print("Columns:", list(frame.columns))
            print(frame.head(15).to_string(index=False))

        else:
            print("Unsupported report format; skipped.")

    except Exception as exc:
        print("Could not inspect report:", repr(exc))

print("=" * 90)
print("PHASE 13 STEP 3.1 - OPTIMIZATION EVIDENCE INSPECTION")
print("=" * 90)

# 1. Inspect selected models.
for name, path in MODELS.items():
    print_model_details(name, path)

# 2. Inspect only Phase 9, Phase 10 and Phase 13 reports.
allowed_extensions = {".json", ".csv"}

for directory in REPORT_DIRS:
    print("\n" + "=" * 90)
    print("REPORT DIRECTORY:", directory.relative_to(ROOT))
    print("=" * 90)

    if not directory.exists():
        print("Directory not found.")
        continue

    files = sorted(
        path for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in allowed_extensions
        and "test" not in path.name.lower()
        and "independent" not in path.name.lower()
    )

    if not files:
        print("No eligible reports found.")
        continue

    for path in files:
        inspect_report(path)

print("\n" + "=" * 90)
print("PHASE 13 STEP 3.1 INSPECTION COMPLETED")
print("=" * 90)
print("Selected models modified: NO")
print("Models retrained: NO")
print("Validation data used for new fitting: NO")
print("Independent test partition accessed: NO")
print("Calibration artifacts modified: NO")
print("=" * 90)
