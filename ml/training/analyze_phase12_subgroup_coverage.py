from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
RESULTS = ROOT / "ml" / "training" / "results" / "phase12"

FILES = {
    "monthly": RESULTS / "phase12_monthly_interval_coverage.csv",
    "duration": RESULTS / "phase12_duration_interval_coverage.csv",
}

print("=" * 85)
print("PHASE 12 - SUBGROUP COVERAGE ANALYSIS")
print("=" * 85)

frames = {}

for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    if frame.empty:
        raise AssertionError(f"{name} report is empty")

    frames[name] = frame

    print("\n" + "=" * 85)
    print(name.upper(), "REPORT")
    print("=" * 85)
    print("File:", path)
    print("Rows:", len(frame))
    print("Columns:", list(frame.columns))
    print("\nFirst records:")
    print(frame.head(12).to_string(index=False))

monthly = frames["monthly"]
duration = frames["duration"]

def find_column(frame, candidates, description):
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    raise AssertionError(
        f"Cannot identify {description}. Available columns: "
        f"{list(frame.columns)}"
    )

def normalize_coverage(series):
    values = pd.to_numeric(series, errors="coerce")

    # Accept either 0-1 fractions or 0-100 percentages.
    if values.dropna().empty:
        raise AssertionError("Coverage column contains no numeric values")

    if values.max() > 1.0:
        values = values / 100.0

    return values

def analyze(frame, group_name):
    dataset_col = find_column(
        frame,
        ["dataset", "dataset_name"],
        "dataset column",
    )

    coverage_col = find_column(
        frame,
        [
            "coverage",
            "empirical_coverage",
            "interval_coverage",
            "coverage_rate",
            "coverage_fraction",
        ],
        "coverage column",
    )

    count_col = find_column(
        frame,
        ["records", "count", "n", "sample_count"],
        "record-count column",
    )

    width_col = find_column(
        frame,
        [
            "mean_interval_width_hours",
            "average_interval_width_hours",
            "mean_width_hours",
            "average_width_hours",
            "interval_width_mean",
            "mean_interval_width",
        ],
        "mean interval width column",
    )

    result = frame.copy()
    result["_coverage_fraction"] = normalize_coverage(
        result[coverage_col]
    )
    result["_records"] = pd.to_numeric(
        result[count_col], errors="coerce"
    )
    result["_mean_width"] = pd.to_numeric(
        result[width_col], errors="coerce"
    )

    assert result["_coverage_fraction"].between(0, 1).all()
    assert result["_records"].notna().all()
    assert (result["_records"] > 0).all()
    assert result["_mean_width"].notna().all()
    assert (result["_mean_width"] >= 0).all()

    print("\n" + "-" * 85)
    print(group_name.upper(), "SUMMARY")
    print("-" * 85)

    summaries = {}

    for dataset, group in result.groupby(dataset_col):
        weighted_coverage = float(
            np.average(
                group["_coverage_fraction"],
                weights=group["_records"],
            )
        )

        weighted_width = float(
            np.average(
                group["_mean_width"],
                weights=group["_records"],
            )
        )

        below_target = group[
            group["_coverage_fraction"] < 0.90
        ]

        summaries[str(dataset)] = {
            "groups": int(len(group)),
            "records": int(group["_records"].sum()),
            "weighted_coverage": weighted_coverage,
            "weighted_mean_interval_width_hours": weighted_width,
            "groups_below_90_percent": int(len(below_target)),
        }

        print(f"\nDataset: {dataset}")
        print("Groups:", len(group))
        print("Records:", int(group["_records"].sum()))
        print("Record-weighted coverage:", f"{weighted_coverage:.4%}")
        print("Record-weighted mean width:", f"{weighted_width:.3f} h")
        print("Groups below 90%:", len(below_target))

        print("\nLowest-coverage groups:")
        display_cols = [
            c for c in group.columns
            if not c.startswith("_")
        ]

        print(
            group.sort_values("_coverage_fraction")
            [display_cols]
            .head(8)
            .to_string(index=False)
        )

        print("\nHighest-width groups:")
        print(
            group.sort_values("_mean_width", ascending=False)
            [display_cols]
            .head(5)
            .to_string(index=False)
        )

    return {
        "dataset_column": dataset_col,
        "coverage_column": coverage_col,
        "count_column": count_col,
        "width_column": width_col,
        "datasets": summaries,
    }

monthly_result = analyze(monthly, "MONTHLY")
duration_result = analyze(duration, "DELIVERY DURATION")

summary = {
    "phase": 12,
    "step": 5,
    "status": "completed",
    "target_coverage": 0.90,
    "test_data_accessed": False,
    "calibration_quantiles_modified": False,
    "models_retrained": False,
    "monthly_analysis": monthly_result,
    "duration_analysis": duration_result,
}

output = RESULTS / "phase12_subgroup_coverage_summary.json"

output.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8",
)

loaded = json.loads(output.read_text(encoding="utf-8"))

assert loaded["status"] == "completed"
assert len(loaded["monthly_analysis"]["datasets"]) == 2
assert len(loaded["duration_analysis"]["datasets"]) == 2

print("\n" + "=" * 85)
print("PHASE 12 STEP 5 COMPLETED")
print("=" * 85)
print("Monthly subgroup analysis: PASSED")
print("Delivery-duration subgroup analysis: PASSED")
print("Datasets analyzed: 2")
print("Target coverage: 90%")
print("Independent test data accessed: NO")
print("Calibration quantiles modified: NO")
print("Models retrained: NO")
print("Summary:", output)
