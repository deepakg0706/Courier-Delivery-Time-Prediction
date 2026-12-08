from pathlib import Path
import gc
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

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

DATASETS = ["real_olist", "synthetic_india"]

MODELS = [
    "dummy_median",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "xgboost",
]

ARTIFACT_ROOT = ROOT / "ml" / "artifacts" / "phase9_candidates"
SPLIT_ROOT = ROOT / "ml" / "training" / "splits"
OUTPUT_DIR = ROOT / "ml" / "training" / "results" / "phase10"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_overall = []
all_monthly = []
all_residuals = []


def calculate_metrics(actual, predicted):
    errors = predicted - actual
    absolute_errors = np.abs(errors)

    return {
        "records": len(actual),
        "mae_hours": float(absolute_errors.mean()),
        "rmse_hours": float(np.sqrt(np.mean(errors ** 2))),
        "mean_signed_error_hours": float(errors.mean()),
        "median_absolute_error_hours": float(
            np.median(absolute_errors)
        ),
        "p90_absolute_error_hours": float(
            np.quantile(absolute_errors, 0.90)
        ),
        "negative_prediction_count": int(
            (predicted < 0).sum()
        ),
    }


def main():
    for dataset in DATASETS:
        print("\n" + "=" * 80)
        print("RESIDUAL ANALYSIS:", dataset.upper())
        print("=" * 80)

        validation_path = (
            SPLIT_ROOT / dataset / "validation.csv"
        )

        validation = pd.read_csv(validation_path)

        validation["split_timestamp"] = pd.to_datetime(
            validation["split_timestamp"],
            errors="raise",
        )

        X = validation[FEATURES]
        actual = validation[TARGET].to_numpy(dtype=float)

        assert len(validation) > 0
        assert np.isfinite(actual).all()

        artifact_dir = ARTIFACT_ROOT / dataset

        for model_name in MODELS:
            model_path = artifact_dir / f"{model_name}.joblib"

            print(f"\nMODEL: {model_name}")

            model = joblib.load(model_path)

            predicted = np.asarray(
                model.predict(X),
                dtype=float,
            )

            assert predicted.shape == actual.shape
            assert np.isfinite(predicted).all()

            errors = predicted - actual
            absolute_errors = np.abs(errors)

            overall = calculate_metrics(actual, predicted)
            overall["dataset"] = dataset
            overall["model"] = model_name

            all_overall.append(overall)

            residual_frame = pd.DataFrame({
                "dataset": dataset,
                "model": model_name,
                "source_record_id": validation[
                    "source_record_id"
                ].to_numpy(),
                "split_timestamp": validation[
                    "split_timestamp"
                ].to_numpy(),
                "actual_hours": actual,
                "predicted_hours": predicted,
                "signed_error_hours": errors,
                "absolute_error_hours": absolute_errors,
            })

            all_residuals.append(residual_frame)

            residual_frame["calendar_month"] = (
                pd.to_datetime(
                    residual_frame["split_timestamp"]
                ).dt.to_period("M").astype(str)
            )

            monthly = (
                residual_frame
                .groupby("calendar_month")
                .apply(
                    lambda group: pd.Series(
                        calculate_metrics(
                            group["actual_hours"].to_numpy(),
                            group["predicted_hours"].to_numpy(),
                        )
                    ),
                    include_groups=False,
                )
                .reset_index()
            )

            monthly["dataset"] = dataset
            monthly["model"] = model_name

            all_monthly.append(monthly)

            print(
                f"MAE: {overall['mae_hours']:.4f} hours | "
                f"RMSE: {overall['rmse_hours']:.4f} hours"
            )
            print(
                "Mean signed error: "
                f"{overall['mean_signed_error_hours']:.4f} hours"
            )
            print(
                "P90 absolute error: "
                f"{overall['p90_absolute_error_hours']:.4f} hours"
            )
            print(
                "Negative predictions:",
                overall["negative_prediction_count"],
            )

            print("\nMonthly MAE:")
            print(
                monthly[
                    ["calendar_month", "records", "mae_hours",
                     "rmse_hours", "mean_signed_error_hours"]
                ].to_string(
                    index=False,
                    float_format=lambda value: f"{value:.3f}",
                )
            )

            del model, predicted, residual_frame, monthly
            gc.collect()

        del validation, X
        gc.collect()

    overall_df = pd.DataFrame(all_overall)
    monthly_df = pd.concat(all_monthly, ignore_index=True)
    residuals_df = pd.concat(all_residuals, ignore_index=True)

    overall_path = OUTPUT_DIR / "validation_residual_summary.csv"
    monthly_path = OUTPUT_DIR / "validation_monthly_errors.csv"
    residuals_path = OUTPUT_DIR / "validation_residuals.csv"

    overall_df.to_csv(overall_path, index=False)
    monthly_df.to_csv(monthly_path, index=False)
    residuals_df.to_csv(residuals_path, index=False)

    report = {
        "phase": 10,
        "step": 2,
        "analysis": "validation_residual_and_temporal_analysis",
        "datasets": DATASETS,
        "models_per_dataset": len(MODELS),
        "total_model_evaluations": len(all_overall),
        "validation_records_evaluated": {
            dataset: int(
                sum(
                    row["records"]
                    for row in all_overall
                    if row["dataset"] == dataset
                    and row["model"] == "dummy_median"
                )
            )
            for dataset in DATASETS
        },
        "test_partitions_used": False,
        "outputs": {
            "overall": str(overall_path),
            "monthly": str(monthly_path),
            "row_level": str(residuals_path),
        },
    }

    report_path = OUTPUT_DIR / "residual_analysis_manifest.json"
    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    assert len(overall_df) == 10
    assert len(monthly_df) > 0
    assert len(residuals_df) == 10 * (14466 + 7500)

    assert overall_df["mae_hours"].notna().all()
    assert monthly_df["mae_hours"].notna().all()

    print("\n" + "=" * 80)
    print("OVERALL RESIDUAL COMPARISON")
    print("=" * 80)

    print(
        overall_df[
            [
                "dataset",
                "model",
                "mae_hours",
                "rmse_hours",
                "mean_signed_error_hours",
                "p90_absolute_error_hours",
                "negative_prediction_count",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 80)
    print("PHASE 10 STEP 2 COMPLETED")
    print("=" * 80)
    print("Overall summary:", overall_path)
    print("Monthly errors:", monthly_path)
    print("Row-level residuals:", residuals_path)
    print("Manifest:", report_path)
    print("Model evaluations:", len(overall_df))
    print("Test partitions used: NO")
    print("Residual analysis validation: PASSED")


if __name__ == "__main__":
    main()
