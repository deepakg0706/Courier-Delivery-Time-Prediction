from pathlib import Path
import pandas as pd
import numpy as np

root = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
folder = root / "dataset" / "processed" / "preprocessing"

datasets = {
    "REAL OLIST": folder / "real_olist_processed.csv",
    "SYNTHETIC INDIA": folder / "synthetic_india_processed.csv",
}

for name, path in datasets.items():
    df = pd.read_csv(path)

    print("\n" + "=" * 85)
    print(name)
    print("=" * 85)

    columns = [
        "item_count",
        "package_weight_kg_sum" if name == "REAL OLIST" else "package_weight_kg",
        "package_volume_cm3_sum" if name == "REAL OLIST" else "package_volume_cm3",
        "pickup_hour",
        "pickup_day_of_week",
        "purchase_to_carrier_hours",
        "actual_delivery_hours",
    ]

    for col in columns:
        values = pd.to_numeric(df[col], errors="coerce")
        valid = values.dropna()

        print(f"\nFEATURE: {col}")
        print("Missing:", int(values.isna().sum()))
        print("Zero:", int((valid == 0).sum()))
        print("Negative:", int((valid < 0).sum()))

        if not valid.empty:
            print("Minimum:", valid.min())
            print("Median:", valid.median())
            print("Maximum:", valid.max())
            print("P99:", valid.quantile(0.99))

    weight_col = (
        "package_weight_kg_sum"
        if name == "REAL OLIST"
        else "package_weight_kg"
    )
    volume_col = (
        "package_volume_cm3_sum"
        if name == "REAL OLIST"
        else "package_volume_cm3"
    )

    weight = pd.to_numeric(df[weight_col], errors="coerce")
    volume = pd.to_numeric(df[volume_col], errors="coerce")

    valid_measurements = (
        weight.notna()
        & volume.notna()
        & (weight > 0)
        & (volume > 0)
    )

    density = weight[valid_measurements] / (
        volume[valid_measurements] / 1_000_000
    )

    print("\nPACKAGE DENSITY (kg/m³)")
    print("Valid rows:", len(density))
    if not density.empty:
        print(density.describe(
            percentiles=[0.01, 0.25, 0.50, 0.75, 0.99]
        ).to_string())

    print("\nCALENDAR FEATURE VALIDATION")
    print("Pickup hour values:", sorted(df["pickup_hour"].dropna().unique()))
    print(
        "Weekday values:",
        sorted(df["pickup_day_of_week"].dropna().unique())
    )

    print(
        "Weekend mismatch count:",
        int(
            (
                df["is_weekend"].astype(bool)
                != df["pickup_day_of_week"].isin([5, 6])
            ).sum()
        )
    )

    print("\nTARGET AND FEATURE CORRELATIONS")
    numeric = df.select_dtypes(include="number")
    if "actual_delivery_hours" in numeric.columns:
        print(
            numeric.corr(numeric_only=True)["actual_delivery_hours"]
            .sort_values(ascending=False)
            .to_string()
        )

print("\nFEATURE QUALITY INSPECTION COMPLETED.")
