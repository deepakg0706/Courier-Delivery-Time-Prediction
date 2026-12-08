from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
SPLIT_DIR = ROOT / "ml" / "training" / "splits"

COLUMNS = [
    "package_weight_kg",
    "package_volume_cm3",
    "purchase_to_carrier_hours",
]

EXPECTED = {
    "real_olist": {
        "package_weight_kg": 16,
        "package_volume_cm3": 16,
        "purchase_to_carrier_hours": 165,
    },
    "synthetic_india": {
        "package_weight_kg": 0,
        "package_volume_cm3": 0,
        "purchase_to_carrier_hours": 0,
    },
}

for dataset, expected in EXPECTED.items():
    print("\n" + "=" * 70)
    print(dataset.upper())
    print("=" * 70)

    totals = {column: 0 for column in COLUMNS}

    for partition in ["train", "validation", "test"]:
        path = SPLIT_DIR / dataset / f"{partition}.csv"
        df = pd.read_csv(path)

        counts = df[COLUMNS].isna().sum()

        print(f"\n{partition.upper()} ({len(df):,} rows)")
        for column in COLUMNS:
            count = int(counts[column])
            totals[column] += count
            print(f"  {column}: {count}")

    print("\nTOTAL MISSING VALUES")
    for column in COLUMNS:
        print(f"  {column}: {totals[column]}")
        assert totals[column] == expected[column], (
            f"{dataset}: {column} expected {expected[column]}, "
            f"found {totals[column]}"
        )

    print("\nDataset-wide missing-value totals: PASSED")

print("\n" + "=" * 70)
print("MISSING-VALUE DIAGNOSTICS PASSED")
print("=" * 70)
