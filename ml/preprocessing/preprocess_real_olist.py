from pathlib import Path
import pandas as pd
import numpy as np

PROJECT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
RAW = PROJECT / "dataset" / "raw" / "real" / "olist_brazilian_ecommerce"
OUTPUT = PROJECT / "dataset" / "processed" / "preprocessing"

OUTPUT.mkdir(parents=True, exist_ok=True)

ORDERS_FILE = RAW / "olist_orders_dataset.csv"
ITEMS_FILE = RAW / "olist_order_items_dataset.csv"
PRODUCTS_FILE = RAW / "olist_products_dataset.csv"
CUSTOMERS_FILE = RAW / "olist_customers_dataset.csv"
SELLERS_FILE = RAW / "olist_sellers_dataset.csv"

OUTPUT_FILE = OUTPUT / "real_olist_processed.csv"
REPORT_FILE = OUTPUT / "real_olist_preprocessing_report.txt"

print("=" * 75)
print("REAL OLIST DATASET PREPROCESSING")
print("=" * 75)

# ------------------------------------------------------------
# 1. VERIFY INPUT FILES
# ------------------------------------------------------------

required_files = [
    ORDERS_FILE,
    ITEMS_FILE,
    PRODUCTS_FILE,
    CUSTOMERS_FILE,
    SELLERS_FILE,
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(f"Required file missing: {file_path}")

print("\n[1/9] Loading original Olist datasets...")

orders = pd.read_csv(ORDERS_FILE)
items = pd.read_csv(ITEMS_FILE)
products = pd.read_csv(PRODUCTS_FILE)
customers = pd.read_csv(CUSTOMERS_FILE)
sellers = pd.read_csv(SELLERS_FILE)

original_order_count = len(orders)
original_item_count = len(items)

print(f"Orders: {len(orders):,}")
print(f"Order items: {len(items):,}")
print(f"Products: {len(products):,}")
print(f"Customers: {len(customers):,}")
print(f"Sellers: {len(sellers):,}")

# ------------------------------------------------------------
# 2. VALIDATE ORDER TIMESTAMPS
# ------------------------------------------------------------

print("\n[2/9] Parsing timestamps...")

date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

for column in date_columns:
    orders[column] = pd.to_datetime(
        orders[column],
        errors="coerce"
    )

delivered_orders = orders[
    orders["order_status"].eq("delivered")
].copy()

missing_carrier = delivered_orders[
    "order_delivered_carrier_date"
].isna().sum()

missing_customer = delivered_orders[
    "order_delivered_customer_date"
].isna().sum()

delivered_orders["actual_delivery_hours"] = (
    delivered_orders["order_delivered_customer_date"]
    - delivered_orders["order_delivered_carrier_date"]
).dt.total_seconds() / 3600

negative_duration_count = (
    delivered_orders["actual_delivery_hours"] < 0
).sum()

zero_duration_count = (
    delivered_orders["actual_delivery_hours"] == 0
).sum()

valid_mask = (
    delivered_orders["order_delivered_carrier_date"].notna()
    & delivered_orders["order_delivered_customer_date"].notna()
    & delivered_orders["actual_delivery_hours"].notna()
    & np.isfinite(delivered_orders["actual_delivery_hours"])
    & (delivered_orders["actual_delivery_hours"] > 0)
)

valid_orders = delivered_orders.loc[valid_mask].copy()

print(f"Original orders: {original_order_count:,}")
print(f"Delivered orders: {len(delivered_orders):,}")
print(f"Missing carrier timestamps: {missing_carrier:,}")
print(f"Missing customer timestamps: {missing_customer:,}")
print(f"Negative durations: {negative_duration_count:,}")
print(f"Zero durations: {zero_duration_count:,}")
print(f"Valid positive-duration orders: {len(valid_orders):,}")

# ------------------------------------------------------------
# 3. AGGREGATE ORDER ITEMS
# ------------------------------------------------------------

print("\n[3/9] Aggregating order items...")

product_columns = [
    "product_id",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]

products = products[product_columns].copy()

items = items.merge(
    products,
    on="product_id",
    how="left",
    validate="many_to_one"
)

items["package_volume_cm3"] = (
    items["product_length_cm"]
    * items["product_height_cm"]
    * items["product_width_cm"]
)

items["measurement_missing"] = (
    items["product_weight_g"].isna()
    | items["package_volume_cm3"].isna()
)

order_items = items.groupby(
    "order_id",
    as_index=False
).agg(
    item_count=("order_item_id", "count"),
    seller_count=("seller_id", "nunique"),
    seller_id=("seller_id", "first"),
    freight_value_brl=("freight_value", "sum"),
    package_weight_g_sum=(
        "product_weight_g",
        lambda values: values.sum(min_count=len(values))
    ),
    package_volume_cm3_sum=(
        "package_volume_cm3",
        lambda values: values.sum(min_count=len(values))
    ),
    measurement_missing_item_count=(
        "measurement_missing",
        "sum"
    ),
)

if order_items["order_id"].duplicated().any():
    raise ValueError("Duplicate order IDs found after item aggregation.")

print(f"Aggregated order records: {len(order_items):,}")

# ------------------------------------------------------------
# 4. JOIN CUSTOMER AND SELLER INFORMATION
# ------------------------------------------------------------

print("\n[4/9] Joining customer and seller information...")

customer_data = customers[
    [
        "customer_id",
        "customer_city",
        "customer_state",
    ]
].rename(
    columns={
        "customer_city": "destination_city",
        "customer_state": "destination_state",
    }
)

seller_data = sellers[
    [
        "seller_id",
        "seller_city",
        "seller_state",
    ]
].rename(
    columns={
        "seller_city": "origin_city",
        "seller_state": "origin_state",
    }
)

merged = valid_orders.merge(
    order_items,
    on="order_id",
    how="inner",
    validate="one_to_one"
)

merged = merged.merge(
    customer_data,
    on="customer_id",
    how="left",
    validate="many_to_one"
)

merged = merged.merge(
    seller_data,
    on="seller_id",
    how="left",
    validate="many_to_one"
)

# ------------------------------------------------------------
# 5. CREATE DELIVERY AND CALENDAR FEATURES
# ------------------------------------------------------------

print("\n[5/9] Creating delivery features...")

merged["purchase_to_carrier_hours"] = (
    merged["order_delivered_carrier_date"]
    - merged["order_purchase_timestamp"]
).dt.total_seconds() / 3600

# Preserve source timestamps, but do not use impossible negative
# purchase-to-carrier durations as model feature values.
negative_purchase_to_carrier_count = int(
    (merged["purchase_to_carrier_hours"] < 0).sum()
)

merged.loc[
    merged["purchase_to_carrier_hours"] < 0,
    "purchase_to_carrier_hours"
] = float("nan")

merged["pickup_hour"] = (
    merged["order_delivered_carrier_date"].dt.hour
)

merged["pickup_day_of_week"] = (
    merged["order_delivered_carrier_date"].dt.dayofweek
)

merged["is_weekend"] = (
    merged["pickup_day_of_week"] >= 5
)

merged["is_cross_state"] = (
    merged["origin_state"] != merged["destination_state"]
)

merged["package_weight_kg_sum"] = (
    merged["package_weight_g_sum"] / 1000
)

# ------------------------------------------------------------
# 6. CREATE PROCESSED ORDER-LEVEL DATASET
# ------------------------------------------------------------

print("\n[6/9] Creating final order-level dataset...")

processed = pd.DataFrame({
    "dataset_source": "real_olist_brazil",

    "order_id": merged["order_id"],
    "customer_id": merged["customer_id"],

    "origin_city": merged["origin_city"],
    "origin_state": merged["origin_state"],

    "destination_city": merged["destination_city"],
    "destination_state": merged["destination_state"],

    "is_cross_state": merged["is_cross_state"],

    "item_count": merged["item_count"],
    "seller_count": merged["seller_count"],

    "freight_value_brl": merged["freight_value_brl"],

    "package_weight_kg_sum": merged["package_weight_kg_sum"],
    "package_volume_cm3_sum": merged["package_volume_cm3_sum"],

    "measurement_missing_item_count": (
        merged["measurement_missing_item_count"]
    ),

    "purchase_datetime": merged["order_purchase_timestamp"],

    "carrier_handover_datetime": (
        merged["order_delivered_carrier_date"]
    ),

    "pickup_hour": merged["pickup_hour"],
    "pickup_day_of_week": merged["pickup_day_of_week"],
    "is_weekend": merged["is_weekend"],

    "purchase_to_carrier_hours": (
        merged["purchase_to_carrier_hours"]
    ),

    "actual_delivery_datetime": (
        merged["order_delivered_customer_date"]
    ),

    "actual_delivery_hours": merged["actual_delivery_hours"],
})

# ------------------------------------------------------------
# 7. VALIDATE PROCESSED DATA
# ------------------------------------------------------------

print("\n[7/9] Validating processed dataset...")

if processed.empty:
    raise ValueError("Processed dataset is empty.")

if processed["order_id"].duplicated().any():
    raise ValueError("Duplicate order IDs in processed dataset.")

if processed["actual_delivery_hours"].isna().any():
    raise ValueError("Missing target values detected.")

if not np.isfinite(processed["actual_delivery_hours"]).all():
    raise ValueError("Non-finite target values detected.")

if (processed["purchase_to_carrier_hours"].dropna() < 0).any():
    raise ValueError("Negative purchase-to-carrier feature values remain.")

if processed["purchase_to_carrier_hours"].isna().sum() < negative_purchase_to_carrier_count:
    raise ValueError("Unexpected missing-feature count after anomaly handling.")

if (processed["actual_delivery_hours"] <= 0).any():
    raise ValueError("Non-positive target values detected.")

if not processed["dataset_source"].eq(
    "real_olist_brazil"
).all():
    raise ValueError("Unexpected dataset source label.")

if (
    processed["actual_delivery_hours"] - (
        (
            processed["actual_delivery_datetime"]
            - processed["carrier_handover_datetime"]
        ).dt.total_seconds() / 3600
    )
).abs().max() > 1e-8:
    raise ValueError("Target timestamp consistency check failed.")

print("Unique order IDs: PASSED")
print("Target completeness: PASSED")
print("Positive target durations: PASSED")
print("Dataset source labels: PASSED")
print("Target timestamp consistency: PASSED")

# ------------------------------------------------------------
# 8. SAVE OUTPUTS
# ------------------------------------------------------------

print("\n[8/9] Saving processed dataset...")

processed.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)

if not OUTPUT_FILE.exists():
    raise FileNotFoundError("Processed CSV was not created.")

# ------------------------------------------------------------
# 9. GENERATE PREPROCESSING REPORT
# ------------------------------------------------------------

print("\n[9/9] Generating preprocessing report...")

report = [
    "REAL OLIST PREPROCESSING REPORT",
    "=" * 65,
    "",
    "SOURCE",
    "Olist Brazilian E-Commerce Dataset",
    "",
    "INPUT COUNTS",
    f"Original orders: {original_order_count:,}",
    f"Original order items: {original_item_count:,}",
    f"Delivered orders: {len(delivered_orders):,}",
    "",
    "TIMESTAMP VALIDATION",
    f"Missing carrier timestamps: {missing_carrier:,}",
    f"Missing customer timestamps: {missing_customer:,}",
    f"Negative target durations: {negative_duration_count:,}",
    f"Zero target durations: {zero_duration_count:,}",
    f"Negative purchase-to-carrier feature values converted to missing: {negative_purchase_to_carrier_count:,}",
    "",
    "PROCESSED DATASET",
    f"Valid records: {len(processed):,}",
    f"Columns: {len(processed.columns)}",
    f"Duplicate order IDs: {processed['order_id'].duplicated().sum()}",
    f"Missing target values: {processed['actual_delivery_hours'].isna().sum()}",
    f"Missing weight values: {processed['package_weight_kg_sum'].isna().sum()}",
    f"Missing volume values: {processed['package_volume_cm3_sum'].isna().sum()}",
    f"Missing purchase-to-carrier feature values: {processed['purchase_to_carrier_hours'].isna().sum()}",
    "",
    "TARGET STATISTICS (HOURS)",
    f"Mean: {processed['actual_delivery_hours'].mean():.4f}",
    f"Median: {processed['actual_delivery_hours'].median():.4f}",
    f"Minimum: {processed['actual_delivery_hours'].min():.4f}",
    f"Maximum: {processed['actual_delivery_hours'].max():.4f}",
    "",
    "IMPORTANT LIMITATIONS",
    "- Target is carrier handover to customer delivery.",
    "- First seller is used as origin proxy for multi-seller orders.",
    "- Freight values are in Brazilian Real (BRL).",
    "- Missing package measurements are preserved, not fabricated.",
    "- Actual delivery datetime and target are audit/target fields, not predictors.",
    "- Outliers have not been automatically removed.",
    "",
    "OUTPUT",
    str(OUTPUT_FILE),
]

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "\n".join(report))

print("\nPREPROCESSING COMPLETED SUCCESSFULLY.")
