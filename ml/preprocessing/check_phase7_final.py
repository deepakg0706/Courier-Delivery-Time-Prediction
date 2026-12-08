from pathlib import Path

root = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
docs = root / "documentation"

for filename in [
    "COMBINED_EDA_FINDINGS.md",
    "REAL_OLIST_EDA_FINDINGS.md",
    "DATASET_FEATURE_COMPATIBILITY.md",
]:
    path = docs / filename
    print(f"\n===== {filename} =====")

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            print(line)

print("\nDOCUMENTATION HEADING INSPECTION COMPLETED.")
