from pathlib import Path
import pandas as pd

PROJECT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
RAW = PROJECT / "dataset" / "raw"

print("=" * 75)
print("PHASE 7 - RAW DATASET INSPECTION")
print("=" * 75)

csv_files = sorted(RAW.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found in dataset/raw.")

for file_path in csv_files:
    print("\n" + "=" * 75)
    print(f"FILE: {file_path.relative_to(PROJECT)}")
    print("=" * 75)

    df = pd.read_csv(file_path, nrows=5)

    total_rows = sum(
        1 for _ in open(file_path, encoding="utf-8-sig")
    ) - 1

    print(f"Columns: {len(df.columns)}")
    print(f"Data rows: {total_rows:,}")
    print("\nColumn names and data types:")

    for column, dtype in df.dtypes.items():
        print(f"  {column:<45} {dtype}")

    print("\nSample records:")
    print(df.head(2).to_string(index=False))

    print("\nFile size:")
    print(f"{file_path.stat().st_size:,} bytes")

print("\n" + "=" * 75)
print(f"TOTAL CSV FILES INSPECTED: {len(csv_files)}")
print("=" * 75)
