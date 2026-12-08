from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "dataset" / "raw" / "real" / "olist_brazilian_ecommerce"
OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed" / "eda" / "real_olist"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("OLIST REAL DATASET - EXPLORATORY DATA ANALYSIS")
print("=" * 65)

required_files = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
}

for name, filename in required_files.items():
    if not (DATA_DIR / filename).exists():
        raise FileNotFoundError(f"Missing required file: {filename}")

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

orders = pd.read_csv(DATA_DIR / required_files["orders"])
items = pd.read_csv(DATA_DIR / required_files["items"])
products = pd.read_csv(DATA_DIR / required_files["products"])
customers = pd.read_csv(DATA_DIR / required_files["customers"])
sellers = pd.read_csv(DATA_DIR / required_files["sellers"])

print("\n===== TABLE DIMENSIONS =====")

tables = {
    "orders": orders,
    "items": items,
    "products": products,
    "customers": customers,
    "sellers": sellers,
}

for name, frame in tables.items():
    print(f"{name:12s}: {len(frame):,} rows, {len(frame.columns)} columns")

# ------------------------------------------------------------
# 2. DATA QUALITY
# ------------------------------------------------------------

report = []

report.append("OLIST REAL DATASET - EDA REPORT")
report.append("=" * 60)

report.append("\n1. TABLE DIMENSIONS")

for name, frame in tables.items():
    report.append(
        f"{name}: {len(frame):,} rows, {len(frame.columns)} columns"
    )

report.append("\n2. MISSING VALUES")

for name, frame in tables.items():
    missing = frame.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    report.append(f"\n{name}:")

    if missing.empty:
        report.append("  No missing values")
    else:
        for column, count in missing.items():
            percentage = count / len(frame) * 100
            report.append(
                f"  {column}: {count:,} ({percentage:.2f}%)"
            )

report.append("\n3. DUPLICATE IDENTIFIERS")

for name, frame in tables.items():
    possible_ids = [
        column for column in frame.columns
        if column.endswith("_id")
    ]

    for column in possible_ids:
        duplicate_count = frame[column].duplicated().sum()

        if duplicate_count:
            report.append(
                f"{name}.{column}: {duplicate_count:,} duplicate values"
            )

# ------------------------------------------------------------
# 3. ORDER STATUS
# ------------------------------------------------------------

report.append("\n4. ORDER STATUS DISTRIBUTION")

status_counts = orders["order_status"].value_counts(dropna=False)

for status, count in status_counts.items():
    percentage = count / len(orders) * 100
    report.append(
        f"{status}: {count:,} ({percentage:.2f}%)"
    )

fig, ax = plt.subplots(figsize=(10, 6))
status_counts.plot(kind="bar", ax=ax)
ax.set_title("Olist Order Status Distribution")
ax.set_xlabel("Order Status")
ax.set_ylabel("Number of Orders")
ax.tick_params(axis="x", rotation=35)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "01_order_status.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------
# 4. TIMESTAMP ANALYSIS
# ------------------------------------------------------------

timestamp_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

for column in timestamp_columns:
    orders[column] = pd.to_datetime(
        orders[column],
        errors="coerce",
    )

report.append("\n5. TIMESTAMP MISSING VALUES")

for column in timestamp_columns:
    missing = orders[column].isna().sum()
    percentage = missing / len(orders) * 100

    report.append(
        f"{column}: {missing:,} ({percentage:.2f}%)"
    )

# ------------------------------------------------------------
# 5. DELIVERY TARGET
# ------------------------------------------------------------

delivered = orders.loc[
    orders["order_status"] == "delivered"
].copy()

delivered["actual_delivery_hours"] = (
    delivered["order_delivered_customer_date"]
    - delivered["order_delivered_carrier_date"]
).dt.total_seconds() / 3600

valid_mask = (
    delivered["order_delivered_carrier_date"].notna()
    & delivered["order_delivered_customer_date"].notna()
    & delivered["actual_delivery_hours"].notna()
)

negative_count = int(
    (delivered["actual_delivery_hours"] < 0).sum()
)

zero_count = int(
    (delivered["actual_delivery_hours"] == 0).sum()
)

valid = delivered.loc[
    valid_mask & (delivered["actual_delivery_hours"] > 0)
].copy()

if valid.empty:
    raise ValueError("No valid positive delivery durations found.")

duration = valid["actual_delivery_hours"]

report.append("\n6. DELIVERY TARGET DEFINITION")
report.append(
    "Target = customer delivery timestamp - carrier handover timestamp"
)
report.append(
    "Interpretation: carrier-to-customer transit duration, not warehouse pickup-to-delivery."
)
report.append(f"Delivered orders: {len(delivered):,}")
report.append(f"Valid positive durations: {len(valid):,}")
report.append(f"Negative durations excluded: {negative_count:,}")
report.append(f"Zero durations excluded: {zero_count:,}")
report.append(
    f"Missing endpoint durations: {int((~valid_mask).sum()):,}"
)

report.append("\n7. DELIVERY DURATION STATISTICS (HOURS)")

statistics = duration.describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

for metric, value in statistics.items():
    report.append(f"{metric}: {value:.4f}")

report.append(
    f"Median in days: {duration.median() / 24:.2f}"
)
report.append(
    f"Mean in days: {duration.mean() / 24:.2f}"
)

# ------------------------------------------------------------
# 6. OUTLIER ANALYSIS
# ------------------------------------------------------------

q1 = duration.quantile(0.25)
q3 = duration.quantile(0.75)
iqr = q3 - q1

lower_bound = max(0, q1 - 1.5 * iqr)
upper_bound = q3 + 1.5 * iqr

iqr_outliers = (
    (duration < lower_bound)
    | (duration > upper_bound)
)

report.append("\n8. OUTLIER ANALYSIS")
report.append(f"IQR lower bound: {lower_bound:.4f} hours")
report.append(f"IQR upper bound: {upper_bound:.4f} hours")
report.append(
    f"IQR outlier count: {int(iqr_outliers.sum()):,}"
)
report.append(
    f"IQR outlier percentage: {iqr_outliers.mean() * 100:.2f}%"
)

# Outliers are identified, not automatically deleted.

fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(duration.clip(upper=duration.quantile(0.99)), bins=60)
ax.set_title("Olist Delivery Duration Distribution (up to P99)")
ax.set_xlabel("Carrier-to-Customer Duration (Hours)")
ax.set_ylabel("Number of Orders")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "02_delivery_duration_histogram.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
ax.boxplot(duration, vert=False, showfliers=True)
ax.set_title("Olist Delivery Duration Boxplot")
ax.set_xlabel("Delivery Duration (Hours)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "03_delivery_duration_boxplot.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------
# 7. MONTHLY DELIVERY TREND
# ------------------------------------------------------------

valid["carrier_month"] = (
    valid["order_delivered_carrier_date"].dt.to_period("M")
)

monthly = (
    valid.groupby("carrier_month")["actual_delivery_hours"]
    .agg(["count", "median", "mean"])
    .reset_index()
)

monthly["carrier_month"] = monthly["carrier_month"].astype(str)

monthly.to_csv(
    OUTPUT_DIR / "monthly_delivery_statistics.csv",
    index=False,
)

fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(
    monthly["carrier_month"],
    monthly["median"],
    marker="o",
)
ax.set_title("Monthly Median Carrier-to-Customer Delivery Duration")
ax.set_xlabel("Carrier Handover Month")
ax.set_ylabel("Median Duration (Hours)")
ax.tick_params(axis="x", rotation=65)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "04_monthly_delivery_trend.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------
# 8. ORDER ITEM AND PRODUCT AGGREGATION
# ------------------------------------------------------------

item_products = items.merge(
    products[
        [
            "product_id",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ]
    ],
    on="product_id",
    how="left",
)

item_products["product_volume_cm3"] = (
    item_products["product_length_cm"]
    * item_products["product_height_cm"]
    * item_products["product_width_cm"]
)

order_item_features = (
    item_products.groupby("order_id")
    .agg(
        item_count=("order_item_id", "count"),
        seller_count=("seller_id", "nunique"),
        seller_id=("seller_id", "first"),
        freight_value_sum=("freight_value", "sum"),
        package_weight_g_sum=(
            "product_weight_g",
            lambda values: values.sum(min_count=1),
        ),
        package_volume_cm3_sum=(
            "product_volume_cm3",
            lambda values: values.sum(min_count=1),
        ),
    )
    .reset_index()
)

# ------------------------------------------------------------
# 9. BUILD EDA ANALYSIS DATASET
# ------------------------------------------------------------

customer_features = customers[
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

seller_features = sellers[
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

analysis = valid[
    [
        "order_id",
        "customer_id",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "actual_delivery_hours",
    ]
].merge(
    order_item_features,
    on="order_id",
    how="left",
).merge(
    customer_features,
    on="customer_id",
    how="left",
).merge(
    seller_features,
    on="seller_id",
    how="left",
)

analysis["is_cross_state"] = (
    analysis["origin_state"] != analysis["destination_state"]
)

analysis.to_csv(
    OUTPUT_DIR / "olist_eda_orders.csv",
    index=False,
)

# ------------------------------------------------------------
# 10. FEATURE AVAILABILITY AND RELATIONSHIPS
# ------------------------------------------------------------

report.append("\n9. AGGREGATED ORDER FEATURE AVAILABILITY")

candidate_columns = [
    "item_count",
    "seller_count",
    "freight_value_sum",
    "package_weight_g_sum",
    "package_volume_cm3_sum",
    "origin_city",
    "origin_state",
    "destination_city",
    "destination_state",
    "is_cross_state",
]

for column in candidate_columns:
    missing = analysis[column].isna().sum()
    percentage = missing / len(analysis) * 100

    report.append(
        f"{column}: missing {missing:,} ({percentage:.2f}%)"
    )

numeric_features = [
    "actual_delivery_hours",
    "item_count",
    "seller_count",
    "freight_value_sum",
    "package_weight_g_sum",
    "package_volume_cm3_sum",
]

correlation = analysis[numeric_features].corr(
    method="spearman",
    numeric_only=True,
)

correlation.to_csv(
    OUTPUT_DIR / "spearman_correlations.csv"
)

report.append("\n10. SPEARMAN CORRELATION WITH DELIVERY DURATION")

for column in numeric_features:
    if column == "actual_delivery_hours":
        continue

    value = correlation.loc[
        "actual_delivery_hours",
        column,
    ]

    report.append(f"{column}: {value:.4f}")

fig, ax = plt.subplots(figsize=(9, 6))
correlation.plot(kind="bar", ax=ax)
ax.set_title("Spearman Correlations of Numeric Order Features")
ax.set_ylabel("Correlation")
ax.tick_params(axis="x", rotation=35)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "05_feature_correlations.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------
# 11. ORIGIN AND DESTINATION STATE DISTRIBUTIONS
# ------------------------------------------------------------

report.append("\n11. TOP ORIGIN STATES")

for state, count in (
    analysis["origin_state"].value_counts().head(10).items()
):
    report.append(f"{state}: {count:,}")

report.append("\n12. TOP DESTINATION STATES")

for state, count in (
    analysis["destination_state"].value_counts().head(10).items()
):
    report.append(f"{state}: {count:,}")

# ------------------------------------------------------------
# 12. SAVE REPORT
# ------------------------------------------------------------

report.append("\n13. IMPORTANT DATA INTERPRETATION")
report.append(
    "Olist is Brazilian e-commerce data from 2016-2018."
)
report.append(
    "Its delivery target measures carrier handover to customer delivery."
)
report.append(
    "It does not provide a universal warehouse pickup timestamp."
)
report.append(
    "Product weights and dimensions may be missing."
)
report.append(
    "Freight value is in Brazilian currency and must not be directly "
    "combined with synthetic Indian-currency freight values."
)
report.append(
    "IQR outliers are flagged for investigation, not automatically removed."
)
report.append(
    "Correlations are exploratory and do not establish causation."
)
report.append(
    "All features must be checked for prediction-time availability "
    "before model training."
)

report_path = OUTPUT_DIR / "EDA_REPORT.txt"

report_path.write_text(
    "\n".join(report),
    encoding="utf-8",
)

print("\n===== DELIVERY TARGET SUMMARY =====")
print(statistics.round(4).to_string())

print("\n===== OUTLIER ANALYSIS =====")
print(f"IQR outliers: {int(iqr_outliers.sum()):,}")
print(f"IQR upper bound: {upper_bound:.2f} hours")

print("\n===== ANALYSIS DATASET =====")
print(f"Rows: {len(analysis):,}")
print(f"Columns: {len(analysis.columns)}")

print("\n===== OUTPUT FILES =====")

for path in sorted(OUTPUT_DIR.iterdir()):
    print(f"{path.name}: {path.stat().st_size:,} bytes")

print("\n===== OLIST EDA COMPLETED SUCCESSFULLY =====")
