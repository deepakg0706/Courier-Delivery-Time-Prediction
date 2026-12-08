from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
OUTPUT_DIR = ROOT / "ml" / "training" / "results" / "phase10"

INPUT = OUTPUT_DIR / "validation_residuals.csv"
OUTPUT = OUTPUT_DIR / "validation_target_range_errors.csv"

df = pd.read_csv(INPUT)

df = df[
    df["model"].isin([
        "hist_gradient_boosting",
        "xgboost",
    ])
].copy()

assert len(df) == 2 * (14466 + 7500)

results = []

RANGES = {
    "real_olist": {
        "edges": [0, 24, 72, 168, 336, 720, np.inf],
        "labels": [
            "0-24h",
            "24-72h",
            "72-168h",
            "168-336h",
            "336-720h",
            "720h+",
        ],
    },
    "synthetic_india": {
        "edges": [0, 12, 24, 48, 72, 120, np.inf],
        "labels": [
            "0-12h",
            "12-24h",
            "24-48h",
            "48-72h",
            "72-120h",
            "120h+",
        ],
    },
}

for dataset, config in RANGES.items():
    subset = df[df["dataset"] == dataset].copy()

    subset["actual_duration_range"] = pd.cut(
        subset["actual_hours"],
        bins=config["edges"],
        labels=config["labels"],
        right=False,
        include_lowest=True,
    )

    for model_name, model_frame in subset.groupby("model"):
        for duration_range, group in model_frame.groupby(
            "actual_duration_range",
            observed=False,
        ):
            if len(group) == 0:
                continue

            errors = group["signed_error_hours"].to_numpy()
            absolute_errors = np.abs(errors)

            results.append({
                "dataset": dataset,
                "model": model_name,
                "actual_duration_range": str(duration_range),
                "records": len(group),
                "actual_mean_hours": float(
                    group["actual_hours"].mean()
                ),
                "predicted_mean_hours": float(
                    group["predicted_hours"].mean()
                ),
                "mae_hours": float(absolute_errors.mean()),
                "rmse_hours": float(
                    np.sqrt(np.mean(errors ** 2))
                ),
                "mean_signed_error_hours": float(errors.mean()),
                "median_absolute_error_hours": float(
                    np.median(absolute_errors)
                ),
                "p90_absolute_error_hours": float(
                    np.quantile(absolute_errors, 0.90)
                ),
            })

result = pd.DataFrame(results)

assert len(result) > 0
assert result["records"].gt(0).all()
assert result["mae_hours"].notna().all()

result.to_csv(OUTPUT, index=False)

for dataset in RANGES:
    print("\n" + "=" * 85)
    print("TARGET-RANGE ANALYSIS:", dataset.upper())
    print("=" * 85)

    view = result[result["dataset"] == dataset]

    print(
        view[
            [
                "model",
                "actual_duration_range",
                "records",
                "actual_mean_hours",
                "predicted_mean_hours",
                "mae_hours",
                "mean_signed_error_hours",
                "p90_absolute_error_hours",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

print("\n" + "=" * 85)
print("PHASE 10 STEP 4 COMPLETED")
print("=" * 85)
print("Output:", OUTPUT)
print("Rows:", len(result))
print("Models analyzed: HistGradientBoosting and XGBoost")
print("Test partitions used: NO")
print("Target-range analysis validation: PASSED")
