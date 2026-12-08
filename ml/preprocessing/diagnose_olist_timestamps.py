import pandas as pd
from pathlib import Path

path = Path(
    r"C:\Projects\Courier-Delivery-Time-Prediction\dataset\processed\preprocessing\real_olist_processed.csv"
)

df = pd.read_csv(path)

column = "purchase_to_carrier_hours"
negative = df[df[column] < 0].copy()

print("=" * 70)
print("OLIST TIMESTAMP DIAGNOSTIC")
print("=" * 70)

print(f"Total records: {len(df):,}")
print(f"Negative durations: {len(negative):,}")
print(f"Zero durations: {(df[column] == 0).sum():,}")
print(f"Minimum duration: {df[column].min()}")
print(f"Maximum duration: {df[column].max()}")

columns = [
    "order_id",
    "purchase_datetime",
    "carrier_handover_datetime",
    column,
    "actual_delivery_hours",
]

print("\nNEGATIVE-DURATION EXAMPLES:")
if negative.empty:
    print("No negative records found.")
else:
    print(negative[columns].head(20).to_string(index=False))

    print("\nNEGATIVE-DURATION STATISTICS:")
    print(negative[column].describe().to_string())

    print("\nDURATION GROUPS:")
    print(
        pd.cut(
            negative[column],
            bins=[-float("inf"), -24, -12, -6, -1, 0],
            labels=["Below -24h", "-24h to -12h", "-12h to -6h",
                    "-6h to -1h", "-1h to 0h"]
        ).value_counts().to_string()
    )

print("\nDIAGNOSTIC COMPLETED.")
