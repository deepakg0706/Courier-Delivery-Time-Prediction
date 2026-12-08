from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
SPLIT_DIR = ROOT / "ml" / "training" / "splits"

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

MISSING_COLUMNS = [
    "package_weight_kg",
    "package_volume_cm3",
    "purchase_to_carrier_hours",
]

EXPECTED = {
    "real_olist": {
        "source_label": "real_olist_brazil",
        "counts": {
            "train": 67505,
            "validation": 14466,
            "test": 14466,
        },
        "missing_totals": {
            "package_weight_kg": 16,
            "package_volume_cm3": 16,
            "purchase_to_carrier_hours": 165,
        },
    },
    "synthetic_india": {
        "source_label": "synthetic_india",
        "counts": {
            "train": 35000,
            "validation": 7500,
            "test": 7500,
        },
        "missing_totals": {
            "package_weight_kg": 0,
            "package_volume_cm3": 0,
            "purchase_to_carrier_hours": 0,
        },
    },
}

EXPECTED_COLUMNS = [
    "dataset_source",
    "source_record_id",
    *FEATURES,
    TARGET,
    "split_timestamp",
]


def validate_dataset(name, config):
    print("\n" + "=" * 75)
    print("VALIDATING:", name.upper())
    print("=" * 75)

    folder = SPLIT_DIR / name
    manifest_path = folder / "split_manifest.json"

    assert manifest_path.exists()

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    assert manifest["dataset"] == name
    assert manifest["split_method"] == "chronological"
    assert manifest["timestamp_overlap"] is False
    assert manifest["features"] == FEATURES
    assert manifest["target"] == TARGET

    print("Split manifest: PASSED")

    frames = {}
    all_ids = []
    missing_totals = {
        column: 0 for column in MISSING_COLUMNS
    }

    for partition in ["train", "validation", "test"]:
        path = folder / f"{partition}.csv"

        assert path.exists(), f"Missing file: {path}"

        frame = pd.read_csv(path)

        assert len(frame) == config["counts"][partition]
        assert frame.columns.tolist() == EXPECTED_COLUMNS

        assert frame["dataset_source"].notna().all()
        assert frame["dataset_source"].eq(
            config["source_label"]
        ).all()

        assert frame["source_record_id"].notna().all()
        assert frame["source_record_id"].is_unique

        frame["split_timestamp"] = pd.to_datetime(
            frame["split_timestamp"],
            errors="raise",
        )

        assert frame["split_timestamp"].notna().all()
        assert frame["split_timestamp"].is_monotonic_increasing

        assert frame[TARGET].notna().all()
        assert np.isfinite(frame[TARGET]).all()
        assert (frame[TARGET] > 0).all()

        numeric_features = frame[FEATURES].select_dtypes(
            include="number"
        )

        assert not np.isinf(
            numeric_features.to_numpy(dtype=float)
        ).any()

        actual_missing = frame[FEATURES].isna().sum()

        for column in MISSING_COLUMNS:
            missing_totals[column] += int(
                actual_missing[column]
            )

        unexpected_missing = [
            column
            for column in FEATURES
            if column not in MISSING_COLUMNS
            and actual_missing[column] > 0
        ]

        assert not unexpected_missing, (
            f"Unexpected missing features: {unexpected_missing}"
        )

        frames[partition] = frame
        all_ids.extend(
            frame["source_record_id"].tolist()
        )

        print(
            f"{partition.upper()}: PASSED "
            f"({len(frame):,} records)"
        )

    expected_total = sum(config["counts"].values())

    assert len(all_ids) == expected_total
    assert len(set(all_ids)) == expected_total

    print("Unique IDs across partitions: PASSED")
    print(
        "Dataset source label:",
        config["source_label"],
        "- PASSED",
    )

    for column in MISSING_COLUMNS:
        expected = config["missing_totals"][column]
        actual = missing_totals[column]

        print(
            f"Missing {column}: "
            f"{actual} (expected {expected})"
        )

        assert actual == expected, (
            f"{name}: {column} total mismatch"
        )

    print("Dataset-wide missing-value policy: PASSED")

    train = frames["train"]
    validation = frames["validation"]
    test = frames["test"]

    assert (
        train["split_timestamp"].max()
        < validation["split_timestamp"].min()
    )

    assert (
        validation["split_timestamp"].max()
        < test["split_timestamp"].min()
    )

    print("Chronological separation: PASSED")

    assert (
        train["split_timestamp"].max()
        == pd.Timestamp(manifest["train_cutoff"])
    )

    assert (
        validation["split_timestamp"].max()
        == pd.Timestamp(manifest["validation_cutoff"])
    )

    print("Manifest cutoff consistency: PASSED")
    print("TOTAL VERIFIED:", expected_total)


def main():
    for name, config in EXPECTED.items():
        validate_dataset(name, config)

    combined_path = (
        ROOT
        / "ml"
        / "training"
        / "phase9_training_split_manifest.json"
    )

    combined = json.loads(
        combined_path.read_text(encoding="utf-8")
    )

    assert combined["phase"] == 9
    assert combined["step"] == 2
    assert combined["status"] == "complete"
    assert len(combined["datasets"]) == 2

    print("\nCombined manifest: PASSED")

    print("\n" + "=" * 75)
    print("ALL TRAINING SPLIT FILES VALIDATED SUCCESSFULLY.")
    print("=" * 75)


if __name__ == "__main__":
    main()
