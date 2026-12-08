import pandas as pd
from pathlib import Path

root = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

raw_file = (
    root / "dataset" / "raw" / "real" /
    "olist_brazilian_ecommerce" / "olist_orders_dataset.csv"
)

processed_file = (
    root / "dataset" / "processed" / "preprocessing" /
    "real_olist_processed.csv"
)

raw = pd.read_csv(raw_file)
processed = pd.read_csv(processed_file)

raw["order_purchase_timestamp"] = pd.to_datetime(
    raw["order_purchase_timestamp"], errors="coerce"
)
raw["order_delivered_carrier_date"] = pd.to_datetime(
    raw["order_delivered_carrier_date"], errors="coerce"
)

negative_ids = processed.loc[
    processed["purchase_to_carrier_hours"] < 0, "order_id"
]

details = raw[raw["order_id"].isin(negative_ids)].copy()

details["source_purchase_to_carrier_hours"] = (
    details["order_delivered_carrier_date"] -
    details["order_purchase_timestamp"]
).dt.total_seconds() / 3600

details = details.sort_values("source_purchase_to_carrier_hours")

print("=" * 75)
print("ORIGINAL OLIST SOURCE VERIFICATION")
print("=" * 75)

print("Negative records found in processed data:", len(negative_ids))
print("Matching original source records:", len(details))

columns = [
    "order_id",
    "order_status",
    "order_purchase_timestamp",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "source_purchase_to_carrier_hours",
]

print("\nMOST EXTREME SOURCE RECORDS:")
print(details[columns].head(10).to_string(index=False))

print("\nLEAST EXTREME SOURCE RECORDS:")
print(details[columns].tail(5).to_string(index=False))

print("\nSOURCE DURATION SUMMARY:")
print(details["source_purchase_to_carrier_hours"].describe().to_string())

print("\nNEGATIVE RECORDS BY ORDER STATUS:")
print(details["order_status"].value_counts(dropna=False).to_string())

print("\nSOURCE VERIFICATION COMPLETED.")
