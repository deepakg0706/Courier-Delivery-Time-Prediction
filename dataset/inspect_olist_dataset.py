from pathlib import Path
import pandas as pd

DATA_DIR = Path(
    r"C:\Projects\Courier-Delivery-Time-Prediction\dataset\raw\real\olist_brazilian_ecommerce"
)

print("\n===== OLIST DATASET INSPECTION =====")

csv_files = sorted(DATA_DIR.glob("*.csv"))

if len(csv_files) != 9:
    raise SystemExit(f"Expected 9 CSV files, found {len(csv_files)}")

print("\n===== FILE INVENTORY =====")

for file in csv_files:
    print(f"{file.name}: {file.stat().st_size / (1024 * 1024):.2f} MB")

print("\n===== CSV ROW COUNTS AND COLUMNS =====")

for file in csv_files:
    header = pd.read_csv(file, nrows=0)
    row_count = 0

    for chunk in pd.read_csv(file, chunksize=100_000):
        row_count += len(chunk)

    print(f"\n{file.name}")
    print(f"Rows: {row_count:,}")
    print(f"Columns ({len(header.columns)}): {list(header.columns)}")

print("\n===== LOADING CORE TABLES =====")

orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv")

print(f"Orders loaded: {len(orders):,}")

print("\n===== ORDER STATUS DISTRIBUTION =====")
print(orders["order_status"].value_counts(dropna=False).to_string())

print("\n===== TIMESTAMP QUALITY =====")

timestamp_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

for column in timestamp_columns:
    orders[column] = pd.to_datetime(orders[column], errors="coerce")
    missing = int(orders[column].isna().sum())
    print(
        f"{column}: missing/invalid={missing:,} "
        f"({missing / len(orders) * 100:.2f}%)"
    )

print("\n===== ORDER ID QUALITY =====")

duplicate_count = int(orders["order_id"].duplicated().sum())

print(f"Duplicate order IDs: {duplicate_count:,}")
print(f"Missing order IDs: {orders['order_id'].isna().sum():,}")

print("\n===== DELIVERY DURATION QUALITY =====")

carrier = orders["order_delivered_carrier_date"]
delivered = orders["order_delivered_customer_date"]

orders["actual_delivery_hours"] = (
    delivered - carrier
).dt.total_seconds() / 3600

valid = (
    carrier.notna()
    & delivered.notna()
    & orders["actual_delivery_hours"].notna()
    & (orders["actual_delivery_hours"] > 0)
    & (delivered >= carrier)
    & (orders["order_status"] == "delivered")
)

negative = int((orders["actual_delivery_hours"] < 0).sum())
zero = int((orders["actual_delivery_hours"] == 0).sum())

print(f"Delivered orders: {(orders['order_status'] == 'delivered').sum():,}")
print(f"Valid positive delivery durations: {valid.sum():,}")
print(f"Negative durations: {negative:,}")
print(f"Zero durations: {zero:,}")
print(f"Missing durations: {orders['actual_delivery_hours'].isna().sum():,}")

if valid.any():
    duration = orders.loc[valid, "actual_delivery_hours"]

    print("\n===== VALID DELIVERY DURATION STATISTICS =====")
    print(duration.describe(percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]).to_string())

print("\n===== CUSTOMER AND SELLER RELATIONSHIPS =====")

items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")

print(f"Order item rows: {len(items):,}")
print(f"Unique orders in items: {items['order_id'].nunique():,}")
print(f"Orders with multiple item rows: {(items.groupby('order_id').size() > 1).sum():,}")

customers = pd.read_csv(DATA_DIR / "olist_customers_dataset.csv")
sellers = pd.read_csv(DATA_DIR / "olist_sellers_dataset.csv")

print(f"Customer rows: {len(customers):,}")
print(f"Unique customer IDs: {customers['customer_id'].nunique():,}")
print(f"Seller rows: {len(sellers):,}")
print(f"Unique seller IDs: {sellers['seller_id'].nunique():,}")

print("\n===== INITIAL DATASET ASSESSMENT =====")

print("Target candidate: actual_delivery_hours")
print("Start timestamp: order_delivered_carrier_date")
print("End timestamp: order_delivered_customer_date")
print("Eligible target records:", int(valid.sum()))

print("\nINSPECTION COMPLETED")
