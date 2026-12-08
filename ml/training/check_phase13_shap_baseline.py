from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
FILE = ROOT / "ml/training/results/phase13/real_olist_shap_sample_values.csv"

data = pd.read_csv(FILE)

print("=" * 85)
print("SAVED SHAP FILE STRUCTURE")
print("=" * 85)

print("\nColumns:")
for column in data.columns:
    print(" -", column)

print("\nFirst 5 rows:")
print(data.head().to_string(index=False))

print("\nPotential baseline/prediction columns:")
for column in data.columns:
    if any(term in column.lower() for term in (
        "base", "expected", "prediction", "output", "reconstruct"
    )):
        print(f"\n{column}")
        print(data[column].describe().to_string())
        print("Unique values (first 10):", data[column].dropna().unique()[:10])

print("\nSHAP baseline check completed.")
