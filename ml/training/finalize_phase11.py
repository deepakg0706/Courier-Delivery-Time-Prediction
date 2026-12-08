from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

SPLIT_ROOT = ROOT / "ml" / "training" / "splits"
RESULT_ROOT = ROOT / "ml" / "training" / "results"
PHASE11 = RESULT_ROOT / "phase11"
PHASE10 = RESULT_ROOT / "phase10"

DOCUMENTATION = ROOT / "documentation"
DOCUMENTATION.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "real_olist": {
        "train_count": 67505,
        "validation_count": 14466,
        "test_count": 14466,
        "source_label": "real_olist_brazil",
        "model": "hist_gradient_boosting",
        "transformation": "log1p",
        "validation_metrics": (
            PHASE10 / "real_olist_log_target_metrics.csv"
        ),
        "test_predictions": (
            PHASE11 / "real_olist_test_predictions.csv"
        ),
    },
    "synthetic_india": {
        "train_count": 35000,
        "validation_count": 7500,
        "test_count": 7500,
        "source_label": "synthetic_india",
        "model": "hist_gradient_boosting",
        "transformation": "none",
        "validation_metrics": (
            RESULT_ROOT
            / "phase9"
            / "synthetic_india"
            / "validation_model_metrics.csv"
        ),
        "test_predictions": (
            PHASE11 / "synthetic_india_test_predictions.csv"
        ),
    },
}

def distribution(values):
    values = pd.Series(values, dtype=float)

    return {
        "records": int(values.count()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std()),
        "p90": float(values.quantile(0.90)),
        "p95": float(values.quantile(0.95)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def metric_row(path, model):
    if not path.exists():
        raise FileNotFoundError(
            f"Validation metrics file missing: {path}"
        )

    frame = pd.read_csv(path)

    if "model" not in frame.columns:
        raise AssertionError(
            f"'model' column missing from {path}"
        )

    selected = frame[
        frame["model"] == model
    ].copy()

    if len(selected) != 1:
        raise AssertionError(
            f"Expected one {model} row in {path}; found {len(selected)}"
        )

    return selected.iloc[0].to_dict()


def fmt(value):
    return f"{value:,.3f}"


PHASE11_MANIFEST = (
    PHASE11 / "phase11_test_evaluation_manifest.json"
)

if not PHASE11_MANIFEST.exists():
    raise FileNotFoundError(
        "Phase 11 test evaluation manifest is missing."
    )

phase11_manifest = json.loads(
    PHASE11_MANIFEST.read_text(encoding="utf-8")
)

if phase11_manifest.get("models_retrained") is not False:
    raise AssertionError(
        "Unexpected model retraining recorded in Phase 11 manifest."
    )

if phase11_manifest.get(
    "test_partitions_used_for_model_selection"
) is not False:
    raise AssertionError(
        "Test partitions must not be used for model selection."
    )

results = {}
verification = {
    "phase": 11,
    "step": 2,
    "status": "passed",
    "original_test_csv_reopened": False,
    "test_predictions_reused_from_saved_outputs": True,
    "models_retrained": False,
    "test_based_tuning": False,
    "datasets": {},
}

for dataset, config in DATASETS.items():
    print("\n" + "=" * 85)
    print("FINAL REPORT ANALYSIS:", dataset.upper())
    print("=" * 85)

    train_path = SPLIT_ROOT / dataset / "train.csv"
    validation_path = SPLIT_ROOT / dataset / "validation.csv"
    prediction_path = config["test_predictions"]

    for path in [train_path, validation_path, prediction_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    # Train and validation partitions are read for distribution analysis.
    train = pd.read_csv(train_path, usecols=["actual_delivery_hours"])
    validation = pd.read_csv(
        validation_path,
        usecols=["actual_delivery_hours"],
    )

    # Use previously saved test predictions; do not reopen test.csv.
    test_predictions = pd.read_csv(prediction_path)

    expected = {
        "train": config["train_count"],
        "validation": config["validation_count"],
        "test": config["test_count"],
    }

    actual_counts = {
        "train": len(train),
        "validation": len(validation),
        "test": len(test_predictions),
    }

    assert actual_counts == expected, (
        f"{dataset}: unexpected partition counts {actual_counts}"
    )

    assert test_predictions["source_record_id"].notna().all()
    assert test_predictions["source_record_id"].is_unique

    actual = test_predictions["actual_hours"].to_numpy(dtype=float)
    predicted = test_predictions["predicted_hours"].to_numpy(dtype=float)

    assert np.isfinite(actual).all()
    assert np.isfinite(predicted).all()
    assert (actual > 0).all()

    # Check saved residual arithmetic.
    expected_signed = predicted - actual
    expected_absolute = np.abs(expected_signed)

    assert np.allclose(
        test_predictions["signed_error_hours"],
        expected_signed,
        rtol=1e-9,
        atol=1e-8,
    )

    assert np.allclose(
        test_predictions["absolute_error_hours"],
        expected_absolute,
        rtol=1e-9,
        atol=1e-8,
    )

    train_stats = distribution(train["actual_delivery_hours"])
    validation_stats = distribution(
        validation["actual_delivery_hours"]
    )
    test_stats = distribution(actual)

    validation_metric = metric_row(
        config["validation_metrics"],
        config["model"],
    )

    test_metric_path = PHASE11 / "test_model_metrics.csv"
    test_metric_frame = pd.read_csv(test_metric_path)

    selected_test_metric = test_metric_frame[
        test_metric_frame["dataset"] == dataset
    ]

    assert len(selected_test_metric) == 1

    test_metric = selected_test_metric.iloc[0].to_dict()

    # Compare the saved test metric with independently recomputed errors.
    recomputed_mae = float(np.mean(expected_absolute))
    recomputed_rmse = float(
        np.sqrt(np.mean(expected_signed ** 2))
    )

    assert np.isclose(
        recomputed_mae,
        float(test_metric["mae_hours"]),
        rtol=1e-8,
        atol=1e-7,
    )

    assert np.isclose(
        recomputed_rmse,
        float(test_metric["rmse_hours"]),
        rtol=1e-8,
        atol=1e-7,
    )

    monthly_path = PHASE11 / "test_monthly_errors.csv"
    range_path = PHASE11 / "test_target_range_errors.csv"

    monthly = pd.read_csv(monthly_path)
    ranges = pd.read_csv(range_path)

    monthly = monthly[
        monthly["dataset"] == dataset
    ].copy()

    ranges = ranges[
        ranges["dataset"] == dataset
    ].copy()

    assert len(monthly) > 0
    assert len(ranges) > 0
    assert int(ranges["records"].sum()) == config["test_count"]

    results[dataset] = {
        "source_label": config["source_label"],
        "model": config["model"],
        "target_transformation": config["transformation"],
        "partition_counts": actual_counts,
        "target_distribution": {
            "train": train_stats,
            "validation": validation_stats,
            "test": test_stats,
        },
        "validation_metrics": {
            "mae_hours": float(validation_metric["mae_hours"]),
            "rmse_hours": float(validation_metric["rmse_hours"]),
            "r2": float(validation_metric["r2"]),
        },
        "test_metrics": {
            "mae_hours": float(test_metric["mae_hours"]),
            "rmse_hours": float(test_metric["rmse_hours"]),
            "median_absolute_error_hours": float(
                test_metric["median_absolute_error_hours"]
            ),
            "r2": float(test_metric["r2"]),
            "p90_absolute_error_hours": float(
                test_metric["p90_absolute_error_hours"]
            ),
            "p95_absolute_error_hours": float(
                test_metric["p95_absolute_error_hours"]
            ),
            "mean_signed_error_hours": float(
                test_metric["mean_signed_error_hours"]
            ),
            "negative_prediction_count": int(
                test_metric["negative_prediction_count"]
            ),
        },
        "monthly_errors": monthly.to_dict(orient="records"),
        "duration_range_errors": ranges.to_dict(orient="records"),
        "prediction_file": str(prediction_path.relative_to(ROOT)),
    }

    verification["datasets"][dataset] = {
        "partition_counts": actual_counts,
        "prediction_count": len(test_predictions),
        "unique_prediction_ids": int(
            test_predictions["source_record_id"].nunique()
        ),
        "residual_arithmetic": "passed",
        "metric_recalculation": "passed",
        "monthly_analysis": "passed",
        "duration_range_analysis": "passed",
    }

    print("Partition counts:", actual_counts)
    print("Training target mean:", fmt(train_stats["mean"]))
    print("Validation target mean:", fmt(validation_stats["mean"]))
    print("Test target mean:", fmt(test_stats["mean"]))
    print("Validation MAE:", fmt(validation_metric["mae_hours"]))
    print("Test MAE:", fmt(test_metric["mae_hours"]))
    print("Prediction and residual checks: PASSED")
    print("Metric recalculation: PASSED")
    print("Monthly and duration-range reports: PASSED")

# Build formal Markdown report.
lines = [
    "# Phase 11 - Independent Test Evaluation Report",
    "",
    "## 1. Evaluation methodology",
    "",
    "- Models were selected using chronological validation data.",
    "- Independent chronological test partitions were evaluated after selection.",
    "- Selected models were not retrained during test evaluation.",
    "- Test results were not used for hyperparameter tuning or model selection.",
    "- Test analysis in this report uses the saved test prediction files.",
    "- All reported prediction errors are measured in hours.",
    "",
    "## 2. Final test results",
    "",
    "| Dataset | Selected model | Transformation | Test records | MAE (h) | RMSE (h) | R2 | P90 AE (h) | Bias (h) |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|",
]

for dataset, result in results.items():
    m = result["test_metrics"]

    lines.append(
        f"| {dataset} | {result['model']} | "
        f"{result['target_transformation']} | "
        f"{result['partition_counts']['test']} | "
        f"{m['mae_hours']:.4f} | "
        f"{m['rmse_hours']:.4f} | "
        f"{m['r2']:.4f} | "
        f"{m['p90_absolute_error_hours']:.4f} | "
        f"{m['mean_signed_error_hours']:.4f} |"
    )

lines.extend([
    "",
    "## 3. Training, validation and test target distributions",
    "",
])

for dataset, result in results.items():
    lines.extend([
        f"### {dataset}",
        "",
        "| Split | Records | Mean (h) | Median (h) | Std (h) | P90 (h) | P95 (h) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    for split in ["train", "validation", "test"]:
        stats = result["target_distribution"][split]

        lines.append(
            f"| {split.title()} | {stats['records']} | "
            f"{stats['mean']:.3f} | {stats['median']:.3f} | "
            f"{stats['std']:.3f} | {stats['p90']:.3f} | "
            f"{stats['p95']:.3f} |"
        )

    lines.append("")

lines.extend([
    "## 4. Validation versus test performance",
    "",
    "| Dataset | Validation MAE (h) | Test MAE (h) | Validation RMSE (h) | Test RMSE (h) |",
    "|---|---:|---:|---:|---:|",
])

for dataset, result in results.items():
    validation_metric = result["validation_metrics"]
    test_metric = result["test_metrics"]

    lines.append(
        f"| {dataset} | "
        f"{validation_metric['mae_hours']:.4f} | "
        f"{test_metric['mae_hours']:.4f} | "
        f"{validation_metric['rmse_hours']:.4f} | "
        f"{test_metric['rmse_hours']:.4f} |"
    )

lines.extend([
    "",
    "## 5. Dataset-specific findings",
    "",
    "### Real Olist Brazil",
    "",
    "- Target: carrier handover to customer delivery.",
    "- The test target mean is substantially lower than the training mean.",
    "- Test R2 is low, indicating limited explained variance in the later period.",
    "- Mean signed error is positive, indicating average overprediction.",
    "- The model performs poorly on very long delivery durations.",
    "- The dataset is Brazilian and does not establish Indian courier accuracy.",
    "",
    "### Synthetic India",
    "",
    "- Target: pickup to delivery.",
    "- The test data is generated from a synthetic simulation.",
    "- Test MAE is approximately 17 hours, with relatively small overall mean bias.",
    "- Long-duration predictions remain less accurate than short and medium durations.",
    "- These results do not establish performance on real Indian courier shipments.",
    "",
    "## 6. Error analysis",
    "",
    "Detailed monthly and actual-duration-range metrics are stored in:",
    "",
    "- `test_monthly_errors.csv`",
    "- `test_target_range_errors.csv`",
    "",
    "The detailed prediction-level files are:",
    "",
    "- `real_olist_test_predictions.csv`",
    "- `synthetic_india_test_predictions.csv`",
    "",
    "## 7. Important limitations",
    "",
    "- Olist is a Brazilian e-commerce dataset, not an Indian courier dataset.",
    "- Olist target semantics differ from the synthetic pickup-to-delivery target.",
    "- Synthetic results are not empirical real-world evidence.",
    "- Temporal distribution changes affect Olist model reliability.",
    "- Extreme delivery delays are difficult for both selected models.",
    "- A point prediction does not provide a calibrated uncertainty interval.",
    "- R2, MAE and RMSE describe this dataset and period, not guaranteed future performance.",
    "",
    "## 8. Final evaluation status",
    "",
    "Both selected models completed independent chronological test evaluation.",
    "The test partitions were not used for model selection or tuning.",
    "No model was retrained using test data.",
    "",
    "Next phase: Phase 12 - Prediction Confidence and Prediction Intervals.",
])

report_path = DOCUMENTATION / "PHASE11_TEST_EVALUATION_REPORT.md"

report_path.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8",
)

summary_path = PHASE11 / "phase11_final_verification.json"

summary_path.write_text(
    json.dumps(verification, indent=4),
    encoding="utf-8",
)

# Final report and output checks.
assert report_path.exists()
assert report_path.stat().st_size > 1000
assert summary_path.exists()

loaded_verification = json.loads(
    summary_path.read_text(encoding="utf-8")
)

assert loaded_verification["status"] == "passed"
assert len(loaded_verification["datasets"]) == 2
assert sum(
    item["prediction_count"]
    for item in loaded_verification["datasets"].values()
) == 21966

print("\n" + "=" * 85)
print("PHASE 11 STEP 2 COMPLETED")
print("=" * 85)
print("Datasets verified: 2")
print("Prediction records verified: 21,966")
print("Residual arithmetic: PASSED")
print("Test metric recalculation: PASSED")
print("Monthly error reports: PASSED")
print("Duration-range reports: PASSED")
print("Original test CSV reopened: NO")
print("Models retrained: NO")
print("Test-based tuning: NO")
print("Report:", report_path)
print("Verification:", summary_path)
print("PHASE 11 FINAL VERIFICATION PASSED")
