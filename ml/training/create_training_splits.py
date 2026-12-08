from pathlib import Path
import json
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
FEATURE_DIR = ROOT / "dataset" / "processed" / "features"
PREPROCESS_DIR = ROOT / "dataset" / "processed" / "preprocessing"
TRAINING_DIR = ROOT / "ml" / "training"
SPLIT_DIR = TRAINING_DIR / "splits"

FEATURES = [
    "item_count",
    "package_weight_kg",
    "package_volume_cm3",
    "pickup_hour_sin",
    "pickup_hour_cos",
    "pickup_day_of_week_sin",
    "pickup_day_of_week_cos",
    "is_weekend",
    "is_cross_state",
    "purchase_to_carrier_hours",
]

TARGET = "actual_delivery_hours"

CONFIGS = [
    {
        "name": "real_olist",
        "id_column": "order_id",
        "timestamp_column": "carrier_handover_datetime",
        "feature_file": FEATURE_DIR / "real_olist_features.csv",
        "source_file": PREPROCESS_DIR / "real_olist_processed.csv",
        "expected_counts": {
            "train": 67505,
            "validation": 14466,
            "test": 14466,
        },
    },
    {
        "name": "synthetic_india",
        "id_column": "shipment_id",
        "timestamp_column": "pickup_datetime",
        "feature_file": FEATURE_DIR / "synthetic_india_features.csv",
        "source_file": PREPROCESS_DIR / "synthetic_india_processed.csv",
        "expected_counts": {
            "train": 35000,
            "validation": 7500,
            "test": 7500,
        },
    },
]

def create_partitions(config):
    print("\n" + "=" * 75)
    print("CREATING:", config["name"].upper())
    print("=" * 75)

    features = pd.read_csv(config["feature_file"])

    timestamps = pd.read_csv(
        config["source_file"],
        usecols=[
            config["id_column"],
            config["timestamp_column"],
        ],
    )

    merged = features.merge(
        timestamps,
        left_on="source_record_id",
        right_on=config["id_column"],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    assert len(merged) == len(features)
    assert merged[config["timestamp_column"]].notna().all()

    merged["split_timestamp"] = pd.to_datetime(
        merged[config["timestamp_column"]],
        errors="raise",
    )

    merged = merged.sort_values(
        "split_timestamp",
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(merged)

    train_position = int(n * 0.70) - 1
    validation_position = int(n * 0.85) - 1

    train_cutoff = merged.loc[
        train_position, "split_timestamp"
    ]

    validation_cutoff = merged.loc[
        validation_position, "split_timestamp"
    ]

    partitions = {
        "train": merged[
            merged["split_timestamp"] <= train_cutoff
        ].copy(),

        "validation": merged[
            (merged["split_timestamp"] > train_cutoff)
            & (merged["split_timestamp"] <= validation_cutoff)
        ].copy(),

        "test": merged[
            merged["split_timestamp"] > validation_cutoff
        ].copy(),
    }

    expected_columns = [
        "dataset_source",
        "source_record_id",
        *FEATURES,
        TARGET,
        "split_timestamp",
    ]

    output_dir = SPLIT_DIR / config["name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    all_ids = []

    for partition_name, frame in partitions.items():
        expected_count = config["expected_counts"][partition_name]

        assert len(frame) == expected_count, (
            f"{partition_name}: expected {expected_count}, "
            f"received {len(frame)}"
        )

        output = frame[expected_columns].copy()

        assert output["source_record_id"].is_unique
        assert output[TARGET].notna().all()
        assert (output[TARGET] > 0).all()

        output_path = output_dir / f"{partition_name}.csv"
        output.to_csv(output_path, index=False, encoding="utf-8")

        all_ids.extend(output["source_record_id"].tolist())

        print(f"{partition_name.upper()}:")
        print("  Records:", len(output))
        print("  File:", output_path)

    assert len(all_ids) == n
    assert len(set(all_ids)) == n

    train = partitions["train"]
    validation = partitions["validation"]
    test = partitions["test"]

    assert train["split_timestamp"].max() < validation["split_timestamp"].min()
    assert validation["split_timestamp"].max() < test["split_timestamp"].min()

    manifest = {
        "dataset": config["name"],
        "split_method": "chronological",
        "split_ratio": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15,
        },
        "timestamp_column": config["timestamp_column"],
        "target": TARGET,
        "features": FEATURES,
        "train_cutoff": str(train["split_timestamp"].max()),
        "validation_cutoff": str(validation["split_timestamp"].max()),
        "partitions": {
            name: {
                "records": len(frame),
                "file": f"{name}.csv",
                "start": str(frame["split_timestamp"].min()),
                "end": str(frame["split_timestamp"].max()),
            }
            for name, frame in partitions.items()
        },
        "total_records": n,
        "unique_records_across_partitions": len(set(all_ids)),
        "timestamp_overlap": False,
    }

    manifest_path = output_dir / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    print("\nChronological partition validation: PASSED")
    print("Unique records across partitions: PASSED")
    print("Manifest:", manifest_path)

    return manifest


def main():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    manifests = [
        create_partitions(config)
        for config in CONFIGS
    ]

    combined_manifest = {
        "phase": 9,
        "step": 2,
        "status": "complete",
        "datasets": manifests,
    }

    output_path = TRAINING_DIR / "phase9_training_split_manifest.json"

    output_path.write_text(
        json.dumps(combined_manifest, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("PHASE 9 STEP 2 COMPLETED")
    print("=" * 75)
    print("Combined manifest:", output_path)


if __name__ == "__main__":
    main()
