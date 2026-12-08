from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "dataset" / "raw" / "synthetic" / "synthetic_courier_shipments.csv"
OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed" / "eda" / "synthetic"

EXPECTED_ROWS = 50_000
TARGET = "actual_delivery_hours"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Synthetic dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

print("=" * 65)
print("SYNTHETIC COURIER DATASET - EXPLORATORY DATA ANALYSIS")
print("=" * 65)

# ============================================================
# BASIC VALIDATION
# ============================================================

required_columns = [
    "shipment_id",
    "dataset_source",
    "origin_city",
    "origin_state",
    "destination_city",
    "destination_state",
    "distance_km",
    "package_weight_kg",
    "package_volume_cm3",
    "item_count",
    "purchase_datetime",
    "pickup_datetime",
    "pickup_hour",
    "pickup_day_of_week",
    "is_weekend",
    "is_cross_state",
    "actual_delivery_datetime",
    TARGET,
]

missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    raise ValueError(f"Required columns missing: {missing_columns}")

print("\n===== DATASET DIMENSIONS =====")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")

if len(df) != EXPECTED_ROWS:
    raise ValueError(
        f"Expected {EXPECTED_ROWS:,} rows, found {len(df):,}"
    )

print("\n===== COLUMN DATA TYPES =====")
print(df.dtypes.to_string())

# ============================================================
# DATA QUALITY
# ============================================================

missing_values = df.isna().sum()
duplicate_rows = int(df.duplicated().sum())
duplicate_ids = int(df["shipment_id"].duplicated().sum())

if duplicate_rows:
    raise ValueError(f"Duplicate rows detected: {duplicate_rows}")

if duplicate_ids:
    raise ValueError(f"Duplicate shipment IDs detected: {duplicate_ids}")

if missing_values.sum():
    print("\nWARNING: Missing values detected.")
else:
    print("\nNo missing values detected.")

if not (df["dataset_source"] == "synthetic_india").all():
    raise ValueError("Unexpected dataset_source values detected.")

if not (df[TARGET] > 0).all():
    raise ValueError("Non-positive delivery durations detected.")

print("\n===== DATA QUALITY SUMMARY =====")
print(f"Duplicate rows: {duplicate_rows:,}")
print(f"Duplicate shipment IDs: {duplicate_ids:,}")
print(f"Total missing values: {int(missing_values.sum()):,}")
print(f"Unique shipment IDs: {df['shipment_id'].nunique():,}")

# ============================================================
# TARGET ANALYSIS
# ============================================================

target = pd.to_numeric(df[TARGET], errors="coerce")
target_stats = target.describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

q1 = target.quantile(0.25)
q3 = target.quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

outlier_mask = (target < lower_bound) | (target > upper_bound)
outlier_count = int(outlier_mask.sum())

print("\n===== DELIVERY DURATION SUMMARY (HOURS) =====")
print(target_stats.round(4).to_string())
print(f"\nMedian days: {target.median() / 24:.2f}")
print(f"Mean days: {target.mean() / 24:.2f}")

print("\n===== OUTLIER ANALYSIS =====")
print(f"IQR lower bound: {lower_bound:.4f} hours")
print(f"IQR upper bound: {upper_bound:.4f} hours")
print(f"IQR outliers: {outlier_count:,}")
print(f"IQR outlier percentage: {outlier_count / len(df) * 100:.2f}%")
print("Outliers are flagged for investigation, not automatically removed.")

# ============================================================
# ROUTE ANALYSIS
# ============================================================

same_state = int((df["is_cross_state"] == 0).sum())
cross_state = int((df["is_cross_state"] == 1).sum())

print("\n===== ROUTE DISTRIBUTION =====")
print(f"Same-state routes: {same_state:,} ({same_state / len(df) * 100:.2f}%)")
print(f"Cross-state routes: {cross_state:,} ({cross_state / len(df) * 100:.2f}%)")

route_stats = (
    df.groupby("is_cross_state")[TARGET]
    .agg(["count", "mean", "median", "std"])
    .reset_index()
)
route_stats["route_type"] = route_stats["is_cross_state"].map(
    {0: "Same-state", 1: "Cross-state"}
)
route_stats.to_csv(OUTPUT_DIR / "route_delivery_statistics.csv", index=False)

# ============================================================
# FEATURE CORRELATIONS
# ============================================================

numeric_df = df.select_dtypes(include=[np.number]).copy()

excluded_from_correlation = {
    "actual_delivery_hours",
}

feature_columns = [
    column for column in numeric_df.columns
    if column not in excluded_from_correlation
    and column != "shipment_id"
]

correlations = (
    numeric_df[feature_columns + [TARGET]]
    .corr(method="spearman")[TARGET]
    .drop(TARGET)
    .sort_values(key=lambda values: values.abs(), ascending=False)
)

correlation_df = correlations.reset_index()
correlation_df.columns = ["feature", "spearman_correlation"]
correlation_df.to_csv(
    OUTPUT_DIR / "spearman_correlations.csv",
    index=False
)

print("\n===== SPEARMAN CORRELATION WITH DELIVERY DURATION =====")
print(correlation_df.to_string(index=False))

# ============================================================
# MONTHLY DELIVERY STATISTICS
# ============================================================

df["pickup_datetime"] = pd.to_datetime(
    df["pickup_datetime"], errors="coerce"
)

df["pickup_month"] = df["pickup_datetime"].dt.to_period("M").astype(str)

monthly_stats = (
    df.groupby("pickup_month")[TARGET]
    .agg(["count", "mean", "median", "std"])
    .reset_index()
)

monthly_stats.to_csv(
    OUTPUT_DIR / "monthly_delivery_statistics.csv",
    index=False
)

print("\n===== MONTHLY DELIVERY STATISTICS (FIRST 12 MONTHS) =====")
print(monthly_stats.head(12).round(2).to_string(index=False))

# ============================================================
# CITY AND STATE COVERAGE
# ============================================================

print("\n===== GEOGRAPHIC COVERAGE =====")
print(f"Unique origin cities: {df['origin_city'].nunique()}")
print(f"Unique destination cities: {df['destination_city'].nunique()}")
print(f"Unique origin states: {df['origin_state'].nunique()}")
print(f"Unique destination states: {df['destination_state'].nunique()}")

# ============================================================
# VISUALIZATIONS
# ============================================================

plt.figure(figsize=(10, 6))
plt.hist(target, bins=60, edgecolor="black")
plt.title("Synthetic Delivery Duration Distribution")
plt.xlabel("Actual delivery duration (hours)")
plt.ylabel("Number of shipments")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_delivery_duration_histogram.png", dpi=150)
plt.close()

plt.figure(figsize=(10, 5))
plt.boxplot(target, orientation="horizontal", showfliers=True)
plt.title("Synthetic Delivery Duration Boxplot")
plt.xlabel("Actual delivery duration (hours)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_delivery_duration_boxplot.png", dpi=150)
plt.close()

plt.figure(figsize=(9, 5))
route_labels = ["Same-state", "Cross-state"]
route_values = [same_state, cross_state]
plt.bar(route_labels, route_values)
plt.title("Synthetic Route Distribution")
plt.xlabel("Route type")
plt.ylabel("Number of shipments")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_route_distribution.png", dpi=150)
plt.close()

plt.figure(figsize=(11, 5))
plt.plot(monthly_stats["pickup_month"], monthly_stats["median"], marker="o")
plt.title("Monthly Median Synthetic Delivery Duration")
plt.xlabel("Pickup month")
plt.ylabel("Median delivery duration (hours)")
plt.xticks(rotation=60)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_monthly_delivery_trend.png", dpi=150)
plt.close()

plot_correlations = correlations.head(10).sort_values()
plt.figure(figsize=(10, 6))
plt.barh(plot_correlations.index, plot_correlations.values)
plt.title("Top Numeric Feature Spearman Correlations")
plt.xlabel("Spearman correlation with delivery duration")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_feature_correlations.png", dpi=150)
plt.close()

# ============================================================
# REPORT
# ============================================================

report_lines = [
    "SYNTHETIC COURIER DATASET - EDA REPORT",
    "=" * 55,
    "",
    "1. DATASET OVERVIEW",
    f"Rows: {len(df):,}",
    f"Columns: {len(df.columns)}",
    f"Unique shipment IDs: {df['shipment_id'].nunique():,}",
    "",
    "2. DATA QUALITY",
    f"Missing values: {int(missing_values.sum()):,}",
    f"Duplicate rows: {duplicate_rows:,}",
    f"Duplicate shipment IDs: {duplicate_ids:,}",
    f"Dataset source labels valid: {(df['dataset_source'] == 'synthetic_india').all()}",
    "",
    "3. DELIVERY TARGET DEFINITION",
    "Target: actual_delivery_hours",
    "This is a simulated target generated by the synthetic data process.",
    "",
    "4. DELIVERY DURATION STATISTICS (HOURS)",
]

for key, value in target_stats.items():
    report_lines.append(f"{key}: {value:.4f}")

report_lines.extend([
    "",
    "5. OUTLIER ANALYSIS",
    f"IQR lower bound: {lower_bound:.4f}",
    f"IQR upper bound: {upper_bound:.4f}",
    f"IQR outliers: {outlier_count:,}",
    f"IQR outlier percentage: {outlier_count / len(df) * 100:.2f}%",
    "Outliers have not been removed.",
    "",
    "6. ROUTE DISTRIBUTION",
    f"Same-state: {same_state:,} ({same_state / len(df) * 100:.2f}%)",
    f"Cross-state: {cross_state:,} ({cross_state / len(df) * 100:.2f}%)",
    "",
    "7. GEOGRAPHIC COVERAGE",
    f"Origin cities: {df['origin_city'].nunique()}",
    f"Destination cities: {df['destination_city'].nunique()}",
    f"Origin states: {df['origin_state'].nunique()}",
    f"Destination states: {df['destination_state'].nunique()}",
    "",
    "8. IMPORTANT INTERPRETATION",
    "This dataset is simulated, not collected from actual courier operations.",
    "The target is generated from programmed assumptions and random noise.",
    "Strong correlations or model scores may reflect those assumptions.",
    "Synthetic performance does not establish real-world accuracy.",
    "Evaluate this dataset separately from the Brazilian Olist dataset.",
    "Do not use actual delivery datetime or actual delivery hours as predictors.",
    "Do not use dataset_source as a predictive feature.",
    "Check every candidate feature for availability at prediction time.",
])

REPORT_FILE = OUTPUT_DIR / "EDA_REPORT.txt"
REPORT_FILE.write_text("\n".join(report_lines), encoding="utf-8")

# ============================================================
# OUTPUT
# ============================================================

print("\n===== OUTPUT FILES =====")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(f"{path.name}: {path.stat().st_size:,} bytes")

print("\n===== SYNTHETIC EDA COMPLETED SUCCESSFULLY =====")
