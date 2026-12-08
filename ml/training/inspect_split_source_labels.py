from pathlib import Path
import pandas as pd
import json

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
SPLIT_DIR = ROOT / "ml" / "training" / "splits"

for dataset in ["real_olist", "synthetic_india"]:
    folder = SPLIT_DIR / dataset

    print("\n" + "=" * 65)
    print(dataset.upper())
    print("=" * 65)

    manifest = json.loads(
        (folder / "split_manifest.json").read_text(encoding="utf-8")
    )

    print("Manifest dataset:", repr(manifest.get("dataset")))

    for partition in ["train", "validation", "test"]:
        path = folder / f"{partition}.csv"
        df = pd.read_csv(path)

        print(f"\n{partition.upper()}:")
        print("Unique dataset_source values:")
        print(df["dataset_source"].value_counts(dropna=False).to_string())

        print("First source_record_id:", repr(df["source_record_id"].iloc[0]))
