from pathlib import Path
import pandas as pd
import json

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

RESULT_DIR = ROOT / "ml" / "training" / "results" / "phase9"
ARTIFACT_DIR = ROOT / "ml" / "artifacts" / "phase9_candidates"
OUTPUT_DIR = ROOT / "ml" / "training" / "results" / "phase10"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["real_olist", "synthetic_india"]

all_results = []
report_lines = []

for dataset in DATASETS:
    print("\n" + "=" * 75)
    print("COMPARING:", dataset.upper())
    print("=" * 75)

    metrics_path = (
        RESULT_DIR / dataset / "validation_model_metrics.csv"
    )

    metrics = pd.read_csv(metrics_path)

    required = {
        "model",
        "mae_hours",
        "rmse_hours",
        "median_absolute_error_hours",
        "r2",
    }

    assert required.issubset(metrics.columns)

    baseline_rows = metrics.loc[
        metrics["model"] == "dummy_median"
    ]

    assert len(baseline_rows) == 1

    baseline_mae = float(
        baseline_rows.iloc[0]["mae_hours"]
    )

    baseline_rmse = float(
        baseline_rows.iloc[0]["rmse_hours"]
    )

    artifact_folder = ARTIFACT_DIR / dataset

    metrics["dataset"] = dataset
    metrics["mae_rank"] = metrics["mae_hours"].rank(
        method="min"
    ).astype(int)

    metrics["rmse_rank"] = metrics["rmse_hours"].rank(
        method="min"
    ).astype(int)

    metrics["mae_improvement_vs_dummy_percent"] = (
        (baseline_mae - metrics["mae_hours"])
        / baseline_mae
        * 100
    )

    metrics["rmse_improvement_vs_dummy_percent"] = (
        (baseline_rmse - metrics["rmse_hours"])
        / baseline_rmse
        * 100
    )

    metrics["artifact_size_mb"] = metrics["model"].apply(
        lambda name: (
            artifact_folder / f"{name}.joblib"
        ).stat().st_size / (1024 * 1024)
    )

    metrics = metrics.sort_values(
        ["mae_rank", "rmse_rank"]
    ).reset_index(drop=True)

    all_results.append(metrics)

    print("\nValidation ranking:")
    print(
        metrics[
            [
                "model",
                "mae_hours",
                "rmse_hours",
                "r2",
                "mae_improvement_vs_dummy_percent",
                "artifact_size_mb",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    best = metrics.iloc[0]

    report_lines.extend([
        "",
        "=" * 75,
        dataset.upper(),
        "=" * 75,
        f"Best MAE candidate: {best['model']}",
        f"Best MAE: {best['mae_hours']:.4f} hours",
        f"Best RMSE: {best['rmse_hours']:.4f} hours",
        f"Best R2: {best['r2']:.6f}",
        (
            "MAE improvement over dummy: "
            f"{best['mae_improvement_vs_dummy_percent']:.2f}%"
        ),
        (
            "Best candidate artifact size: "
            f"{best['artifact_size_mb']:.2f} MB"
        ),
        "",
        "MODEL RANKING BY MAE",
    ])

    for _, row in metrics.iterrows():
        report_lines.append(
            f"{int(row['mae_rank'])}. {row['model']} | "
            f"MAE={row['mae_hours']:.4f}h | "
            f"RMSE={row['rmse_hours']:.4f}h | "
            f"R2={row['r2']:.5f}"
        )

combined = pd.concat(all_results, ignore_index=True)

csv_path = OUTPUT_DIR / "candidate_comparison.csv"
combined.to_csv(csv_path, index=False)

report_path = OUTPUT_DIR / "candidate_comparison_report.txt"

report_lines.insert(
    0,
    "PHASE 10 - INITIAL CANDIDATE MODEL COMPARISON",
)

report_lines.extend([
    "",
    "IMPORTANT NOTES",
    "- Results use validation partitions only.",
    "- Test partitions were not loaded or evaluated.",
    "- Datasets are evaluated independently.",
    "- Synthetic results are not evidence of real Indian courier accuracy.",
    "- Rankings are provisional and do not establish final model selection.",
])

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)

print("\n" + "=" * 75)
print("PHASE 10 STEP 1 COMPLETED")
print("=" * 75)
print("Comparison CSV:", csv_path)
print("Comparison report:", report_path)
print("Total candidate rows:", len(combined))
print("Test partitions used: NO")

assert len(combined) == 10
assert combined.groupby("dataset").size().to_dict() == {
    "real_olist": 5,
    "synthetic_india": 5,
}

print("Comparison output verification: PASSED")
