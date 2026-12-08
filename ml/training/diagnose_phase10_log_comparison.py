from pathlib import Path
import pandas as pd

root = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
directory = root / "ml" / "training" / "results" / "phase10"

files = {
    "original": directory / "validation_residuals.csv",
    "olist_log": directory / "real_olist_log_target_validation_residuals.csv",
    "synthetic_log": directory / "synthetic_india_log_target_validation_residuals.csv",
}

for name, path in files.items():
    print("\n" + "=" * 75)
    print(name.upper())
    print("=" * 75)

    if not path.exists():
        print("MISSING:", path)
        continue

    frame = pd.read_csv(path)

    print("Rows:", len(frame))
    print("Columns:", frame.columns.tolist())

    if "dataset" in frame.columns:
        print("\nDataset counts:")
        print(frame["dataset"].value_counts().to_string())

    if "model" in frame.columns:
        print("\nModel counts:")
        print(frame["model"].value_counts().to_string())

    if "source_record_id" in frame.columns:
        print(
            "\nUnique record IDs:",
            frame["source_record_id"].nunique()
        )

print("\nDIAGNOSTIC COMPLETED")
