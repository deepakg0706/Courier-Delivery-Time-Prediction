from pathlib import Path
import pandas as pd

project = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
data_dir = project / "dataset" / "processed" / "preprocessing"
docs_dir = project / "documentation"

report = data_dir / "combined_preprocessing_validation_report.txt"
inventory = data_dir / "comparable_feature_inventory.csv"

print("=" * 75)
print("PHASE 7 ARTIFACT VERIFICATION")
print("=" * 75)

for path in [report, inventory]:
    if not path.exists():
        raise FileNotFoundError(f"Expected artifact missing: {path}")
    print(f"EXISTS: {path.name} ({path.stat().st_size:,} bytes)")

report_text = report.read_text(encoding="utf-8")

required_report_text = [
    "Real Olist: 96,437",
    "Synthetic India: 50,000",
    "Source-confirmed negative purchase-to-carrier anomalies: 165",
    "Purchase-to-carrier feature values converted to missing: 165",
    "Negative non-missing purchase-to-carrier feature values: 0",
    "Purchase-to-carrier anomaly handling: PASSED",
    "Both processed datasets passed independent validation.",
]

for phrase in required_report_text:
    if phrase not in report_text:
        raise AssertionError(f"Report verification failed: {phrase}")
    print("REPORT CHECK: PASSED -", phrase)

features = pd.read_csv(inventory)

if len(features) != 14:
    raise AssertionError(f"Expected 14 feature rows; found {len(features)}")

if features["feature"].duplicated().any():
    raise AssertionError("Duplicate feature names found.")

print("\nFeature inventory rows:", len(features))
print("Feature inventory columns:", list(features.columns))
print("Feature inventory verification: PASSED")

print("\n" + "=" * 75)
print("DOCUMENTATION INSPECTION")
print("=" * 75)

doc_names = [
    "COMBINED_EDA_FINDINGS.md",
    "DATASET_FEATURE_COMPATIBILITY.md",
    "REAL_OLIST_EDA_FINDINGS.md",
]

terms = [
    "purchase_to_carrier",
    "carrier handover",
    "preprocessing",
    "negative",
    "anomal",
]

for name in doc_names:
    path = docs_dir / name
    print(f"\nDOCUMENT: {name}")

    if not path.exists():
        print("NOT FOUND")
        continue

    lines = path.read_text(encoding="utf-8").splitlines()
    matches = []

    for index, line in enumerate(lines):
        if any(term.casefold() in line.casefold() for term in terms):
            matches.append((index, line.strip()))

    if not matches:
        print("No matching documentation lines found.")
        continue

    for index, line in matches[:20]:
        print(f"L{index + 1}: {line}")

print("\nARTIFACT VERIFICATION PASSED.")
