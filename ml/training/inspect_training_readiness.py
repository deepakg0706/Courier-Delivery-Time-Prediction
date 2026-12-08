from pathlib import Path
import json
import math
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
FEATURE_DIR = ROOT / "dataset" / "processed" / "features"
PREPROCESS_DIR = ROOT / "dataset" / "processed" / "preprocessing"
OUTPUT_DIR = ROOT / "ml" / "training"

CONFIGS = [
    {
        "name": "real_olist",
        "feature_file": FEATURE_DIR / "real_olist_features.csv",
        "source_file": PREPROCESS_DIR / "real_olist_processed.csv",
        "id_column": "order_id",
        "timestamp_column": "carrier_handover_datetime",
        "expected_rows": 96437,
    },
    {
        "name": "synthetic_india",
        "feature_file": FEATURE_DIR / "synthetic_india_features.csv",
        "source_file": PREPROCESS_DIR / "synthetic_india_processed.csv",
        "id_column": "shipment_id",
        "timestamp_column": "pickup_datetime",
        "expected_rows": 50000,
    },
]

def inspect_dataset(config):
    print("\n" + "=" * 78)
    print("DATASET:", config["name"].upper())
    print("=" * 78)

    feature_path = config["feature_file"]
    source_path = config["source_file"]

    if not feature_path.exists():
        raise FileNotFoundError(feature_path)

    if not source_path.exists():
        raise FileNotFoundError(source_path)

    features = pd.read_csv(feature_path)
    timestamps = pd.read_csv(
        source_path,
        usecols=[
            config["id_column"],
            config["timestamp_column"],
        ],
    )

    assert len(features) == config["expected_rows"]
    assert len(timestamps) == config["expected_rows"]
    print("Expected record count: PASSED")

    assert features["source_record_id"].is_unique
    assert timestamps[config["id_column"]].is_unique
    print("Unique identifiers: PASSED")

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
        errors="coerce",
    )

    missing_dates = int(merged["split_timestamp"].isna().sum())
    assert missing_dates == 0, (
        f"Missing or invalid timestamps: {missing_dates}"
    )

    assert merged["actual_delivery_hours"].notna().all()
    assert (merged["actual_delivery_hours"] > 0).all()

    print("Timestamp and target completeness: PASSED")
    print("Timestamp column:", config["timestamp_column"])
    print("Earliest timestamp:", merged["split_timestamp"].min())
    print("Latest timestamp:", merged["split_timestamp"].max())

    ordered = merged.sort_values(
        "split_timestamp",
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(ordered)
    train_position = math.floor(n * 0.70) - 1
    validation_position = math.floor(n * 0.85) - 1

    train_cutoff = ordered.loc[
        train_position, "split_timestamp"
    ]
    validation_cutoff = ordered.loc[
        validation_position, "split_timestamp"
    ]

    assert train_cutoff < validation_cutoff

    train = ordered[
        ordered["split_timestamp"] <= train_cutoff
    ]

    validation = ordered[
        (ordered["split_timestamp"] > train_cutoff)
        & (ordered["split_timestamp"] <= validation_cutoff)
    ]

    test = ordered[
        ordered["split_timestamp"] > validation_cutoff
    ]

    assert len(train) + len(validation) + len(test) == n
    assert len(train) > 0 and len(validation) > 0 and len(test) > 0

    # Verify that no identical timestamp appears in multiple partitions.
    assert train["split_timestamp"].max() < validation["split_timestamp"].min()
    assert validation["split_timestamp"].max() < test["split_timestamp"].min()

    partitions = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    results = {
        "dataset": config["name"],
        "total_records": n,
        "timestamp_column": config["timestamp_column"],
        "earliest_timestamp": str(ordered["split_timestamp"].min()),
        "latest_timestamp": str(ordered["split_timestamp"].max()),
        "train_cutoff": str(train_cutoff),
        "validation_cutoff": str(validation_cutoff),
        "partitions": {},
    }

    for name, frame in partitions.items():
        target = frame["actual_delivery_hours"]

        details = {
            "records": len(frame),
            "percentage": round(len(frame) / n * 100, 2),
            "start": str(frame["split_timestamp"].min()),
            "end": str(frame["split_timestamp"].max()),
            "target_mean_hours": round(float(target.mean()), 4),
            "target_median_hours": round(float(target.median()), 4),
            "target_std_hours": round(float(target.std()), 4),
        }

        results["partitions"][name] = details

        print(f"\n{name.upper()}")
        print("Records:", details["records"])
        print("Percentage:", details["percentage"], "%")
        print("Date range:", details["start"], "to", details["end"])
        print("Target mean:", details["target_mean_hours"], "hours")
        print("Target median:", details["target_median_hours"], "hours")

    print("\nChronological ordering: PASSED")
    print("No timestamp overlap between partitions: PASSED")
    print("All records assigned exactly once: PASSED")

    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = [
        inspect_dataset(config)
        for config in CONFIGS
    ]

    json_path = OUTPUT_DIR / "phase9_split_readiness.json"
    report_path = OUTPUT_DIR / "phase9_split_readiness_report.txt"

    json_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    lines = [
        "PHASE 9 - TRAINING DATA READINESS",
        "=" * 65,
        "",
        "Proposed chronological split: 70% train / 15% validation / 15% test",
        "Identical timestamps are kept in the same partition.",
        "Datasets are evaluated separately.",
        "No model has been trained in this step.",
        "",
    ]

    for result in results:
        lines.extend([
            result["dataset"].upper(),
            "-" * 65,
            f"Records: {result['total_records']}",
            f"Timestamp: {result['timestamp_column']}",
            f"Train cutoff: {result['train_cutoff']}",
            f"Validation cutoff: {result['validation_cutoff']}",
            "",
        ])

        for name, details in result["partitions"].items():
            lines.append(
                f"{name}: {details['records']} records "
                f"({details['percentage']}%)"
            )
            lines.append(
                f"  Target mean: {details['target_mean_hours']} hours"
            )
            lines.append(
                f"  Target median: {details['target_median_hours']} hours"
            )

        lines.append("")

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("PHASE 9 STEP 1 READINESS INSPECTION PASSED")
    print("=" * 78)
    print("JSON:", json_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
