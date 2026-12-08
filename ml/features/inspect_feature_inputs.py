from pathlib import Path
import pandas as pd

root = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
folder = root / "dataset" / "processed" / "preprocessing"

files = {
    "REAL OLIST": folder / "real_olist_processed.csv",
    "SYNTHETIC INDIA": folder / "synthetic_india_processed.csv",
    "FEATURE INVENTORY": folder / "comparable_feature_inventory.csv",
}

for name, path in files.items():
    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    print("File:", path.name)
    print("Shape:", df.shape)

    if name == "FEATURE INVENTORY":
        print(df.to_string(index=False))
        continue

    print("\nCOLUMN INFORMATION")
    print(df.dtypes.to_string())

    print("\nMISSING VALUES")
    print(df.isna().sum().to_string())

    print("\nFIRST THREE ROWS")
    print(df.head(3).to_string(index=False))

    if "actual_delivery_hours" in df.columns:
        print("\nTARGET SUMMARY")
        print(df["actual_delivery_hours"].describe().to_string())

print("\nFEATURE INPUT INSPECTION COMPLETED.")
