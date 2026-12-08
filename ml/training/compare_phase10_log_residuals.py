from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
RESULT_DIR = ROOT / "ml" / "training" / "results" / "phase10"

original_path = RESULT_DIR / "validation_residuals.csv"

datasets = {
    "real_olist": {
        "log_file": "real_olist_log_target_validation_residuals.csv",
        "edges": [0, 24, 72, 168, 336, 720, np.inf],
        "labels": [
            "0-24h", "24-72h", "72-168h",
            "168-336h", "336-720h", "720h+",
        ],
        "expected": 14466,
    },
    "synthetic_india": {
        "log_file": "synthetic_india_log_target_validation_residuals.csv",
        "edges": [0, 12, 24, 48, 72, 120, np.inf],
        "labels": [
            "0-12h", "12-24h", "24-48h",
            "48-72h", "72-120h", "120h+",
        ],
        "expected": 7500,
    },
}

original_all = pd.read_csv(original_path)

original_all = original_all[
    original_all["model"] == "hist_gradient_boosting"
].copy()

all_overall = []
all_monthly = []
all_ranges = []

for dataset, config in datasets.items():
    print("\n" + "=" * 85)
    print("COMPARING:", dataset.upper())
    print("=" * 85)

    original_df = original_all[
        original_all["dataset"] == dataset
    ].copy()

    log_df = pd.read_csv(
        RESULT_DIR / config["log_file"]
    )

    # Filter log experiment to the same model.
    log_df = log_df[
        log_df["model"] == "hist_gradient_boosting"
    ].copy()

    assert len(original_df) == config["expected"]
    assert len(log_df) == config["expected"]

    original_ids = set(
        original_df["source_record_id"].astype(str)
    )
    log_ids = set(
        log_df["source_record_id"].astype(str)
    )

    assert original_ids == log_ids, (
        f"Validation IDs differ for {dataset}"
    )

    original_df["experiment"] = "original_target"
    log_df["experiment"] = "log_target"

    combined = pd.concat(
        [original_df, log_df],
        ignore_index=True,
    )

    combined["split_timestamp"] = pd.to_datetime(
        combined["split_timestamp"],
        errors="raise",
    )

    combined["calendar_month"] = (
        combined["split_timestamp"]
        .dt.to_period("M")
        .astype(str)
    )

    combined["actual_duration_range"] = pd.cut(
        combined["actual_hours"],
        bins=config["edges"],
        labels=config["labels"],
        right=False,
        include_lowest=True,
    )

    assert combined["signed_error_hours"].notna().all()
    assert combined["absolute_error_hours"].notna().all()

    for experiment, group in combined.groupby("experiment"):
        errors = group["signed_error_hours"].to_numpy()
        absolute = np.abs(errors)

        all_overall.append({
            "dataset": dataset,
            "experiment": experiment,
            "records": len(group),
            "mae_hours": float(absolute.mean()),
            "rmse_hours": float(np.sqrt(np.mean(errors ** 2))),
            "median_absolute_error_hours": float(
                np.median(absolute)
            ),
            "p90_absolute_error_hours": float(
                np.quantile(absolute, 0.90)
            ),
            "mean_signed_error_hours": float(errors.mean()),
            "negative_prediction_count": int(
                (group["predicted_hours"] < 0).sum()
            ),
        })

    for (experiment, month), group in combined.groupby(
        ["experiment", "calendar_month"]
    ):
        errors = group["signed_error_hours"].to_numpy()

        all_monthly.append({
            "dataset": dataset,
            "experiment": experiment,
            "calendar_month": month,
            "records": len(group),
            "mae_hours": float(
                group["absolute_error_hours"].mean()
            ),
            "rmse_hours": float(np.sqrt(np.mean(errors ** 2))),
            "mean_signed_error_hours": float(errors.mean()),
        })

    for (experiment, duration_range), group in combined.groupby(
        ["experiment", "actual_duration_range"],
        observed=False,
    ):
        if len(group) == 0:
            continue

        errors = group["signed_error_hours"].to_numpy()
        absolute = np.abs(errors)

        all_ranges.append({
            "dataset": dataset,
            "experiment": experiment,
            "actual_duration_range": str(duration_range),
            "records": len(group),
            "actual_mean_hours": float(
                group["actual_hours"].mean()
            ),
            "predicted_mean_hours": float(
                group["predicted_hours"].mean()
            ),
            "mae_hours": float(absolute.mean()),
            "rmse_hours": float(
                np.sqrt(np.mean(errors ** 2))
            ),
            "mean_signed_error_hours": float(errors.mean()),
            "p90_absolute_error_hours": float(
                np.quantile(absolute, 0.90)
            ),
        })

    print("Original validation records:", len(original_df))
    print("Log-target validation records:", len(log_df))
    print("Same validation IDs: PASSED")

overall = pd.DataFrame(all_overall)
monthly = pd.DataFrame(all_monthly)
ranges = pd.DataFrame(all_ranges)

overall_path = RESULT_DIR / "hgb_original_vs_log_overall.csv"
monthly_path = RESULT_DIR / "hgb_original_vs_log_monthly.csv"
ranges_path = RESULT_DIR / "hgb_original_vs_log_target_ranges.csv"

overall.to_csv(overall_path, index=False)
monthly.to_csv(monthly_path, index=False)
ranges.to_csv(ranges_path, index=False)

for dataset in datasets:
    print("\n" + "=" * 85)
    print("OVERALL COMPARISON:", dataset.upper())
    print("=" * 85)

    print(
        overall[overall["dataset"] == dataset].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\nMONTHLY COMPARISON")

    print(
        monthly[monthly["dataset"] == dataset].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\nDELIVERY-DURATION RANGE COMPARISON")

    print(
        ranges[ranges["dataset"] == dataset].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

assert len(overall) == 4
assert len(monthly) > 0
assert len(ranges) > 0

for dataset, config in datasets.items():
    counts = overall[
        overall["dataset"] == dataset
    ]["records"].tolist()

    assert counts == [config["expected"], config["expected"]]

print("\n" + "=" * 85)
print("PHASE 10 STEP 6 COMPLETED")
print("=" * 85)
print("Overall:", overall_path)
print("Monthly:", monthly_path)
print("Target ranges:", ranges_path)
print("Same validation records: PASSED")
print("Test partitions used: NO")
print("Comparison validation: PASSED")
