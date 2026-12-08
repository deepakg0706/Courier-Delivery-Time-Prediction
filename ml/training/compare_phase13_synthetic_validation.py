from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

TRAIN_PATH = ROOT / "ml/training/splits/synthetic_india/train.csv"
VALIDATION_PATH = ROOT / "ml/training/splits/synthetic_india/validation.csv"

BASELINE_PATH = (
    ROOT / "ml/artifacts/phase10_selected/synthetic_india/"
    "hist_gradient_boosting.joblib"
)

OUTPUT = ROOT / "ml/training/results/phase13/optimization_cv"
OUTPUT.mkdir(parents=True, exist_ok=True)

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

CANDIDATE_PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 350,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 30,
    "l2_regularization": 5.0,
    "max_depth": None,
    "early_stopping": False,
    "random_state": 42,
}


def metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "bias": float(np.mean(predicted - actual)),
    }


def main():
    print("=" * 85)
    print("PHASE 13 STEP 3.3 — SYNTHETIC INDIA SECONDARY VALIDATION")
    print("=" * 85)

    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)

    for name, df in [("train", train), ("validation", validation)]:
        missing = [
            column for column in FEATURES + [TARGET]
            if column not in df.columns
        ]
        if missing:
            raise ValueError(f"{name} missing columns: {missing}")

    X_train = train[FEATURES].copy()
    y_train = train[TARGET].astype(float)

    X_validation = validation[FEATURES].copy()
    y_validation = validation[TARGET].astype(float)

    baseline = joblib.load(BASELINE_PATH)

    print("Baseline artifact loaded:", BASELINE_PATH)
    print("Training rows:", len(train))
    print("Validation rows:", len(validation))

    print("\nFitting candidate on original training partition only...")
    candidate = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            HistGradientBoostingRegressor(**CANDIDATE_PARAMS),
        ),
    ])

    candidate.fit(X_train, y_train)

    print("Candidate fitting completed.")

    baseline_predictions = baseline.predict(X_validation)
    candidate_predictions = candidate.predict(X_validation)

    if not (
        np.isfinite(baseline_predictions).all()
        and np.isfinite(candidate_predictions).all()
    ):
        raise ValueError("Non-finite validation predictions detected.")

    baseline_metrics = metrics(y_validation, baseline_predictions)
    candidate_metrics = metrics(y_validation, candidate_predictions)

    print("\n" + "=" * 85)
    print("VALIDATION METRICS")
    print("=" * 85)

    comparison = pd.DataFrame([
        {"model": "phase10_baseline", **baseline_metrics},
        {"model": "fewer_leaves_regularized", **candidate_metrics},
    ])

    print(comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.5f}",
    ))

    mae_change = (
        baseline_metrics["mae"] - candidate_metrics["mae"]
    )
    rmse_change = (
        baseline_metrics["rmse"] - candidate_metrics["rmse"]
    )

    print("\nCandidate MAE improvement (hours):", round(mae_change, 6))
    print("Candidate RMSE improvement (hours):", round(rmse_change, 6))

    predictions_path = (
        OUTPUT / "phase13_synthetic_validation_comparison_predictions.csv"
    )

    prediction_output = pd.DataFrame({
        "source_record_id": (
            validation["source_record_id"]
            if "source_record_id" in validation.columns
            else np.arange(len(validation))
        ),
        "actual_delivery_hours": y_validation,
        "baseline_prediction_hours": baseline_predictions,
        "candidate_prediction_hours": candidate_predictions,
        "baseline_absolute_error": np.abs(
            y_validation.to_numpy() - baseline_predictions
        ),
        "candidate_absolute_error": np.abs(
            y_validation.to_numpy() - candidate_predictions
        ),
    })

    prediction_output.to_csv(predictions_path, index=False)

    metrics_path = OUTPUT / "phase13_synthetic_validation_comparison.csv"
    comparison.to_csv(metrics_path, index=False)

    manifest = {
        "phase": 13,
        "step": "3.3",
        "dataset": "synthetic_india",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_artifact": str(BASELINE_PATH),
        "training_file": str(TRAIN_PATH),
        "validation_file": str(VALIDATION_PATH),
        "training_rows": len(train),
        "validation_rows": len(validation),
        "candidate_parameters": CANDIDATE_PARAMS,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "candidate_mae_improvement_hours": mae_change,
        "candidate_rmse_improvement_hours": rmse_change,
        "validation_is_independent_final_test": False,
        "validation_was_used_in_phase10_selection": True,
        "test_partition_accessed": False,
        "phase12_calibration_data_accessed": False,
        "phase10_selected_artifact_modified": False,
        "phase12_calibrated_artifact_modified": False,
        "phase13_explainability_outputs_modified": False,
        "candidate_model_saved": False,
        "predictions_file": str(predictions_path),
        "metrics_file": str(metrics_path),
        "interpretation": (
            "Secondary validation diagnostic only; not an untouched holdout."
        ),
    }

    manifest_path = OUTPUT / "phase13_synthetic_validation_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nSaved metrics:", metrics_path)
    print("Saved predictions:", predictions_path)
    print("Saved manifest:", manifest_path)

    print("\nTEST PARTITION ACCESSED: NO")
    print("PHASE 12 CALIBRATION DATA ACCESSED: NO")
    print("ORIGINAL MODEL ARTIFACT MODIFIED: NO")
    print("CANDIDATE MODEL SAVED: NO")
    print("\nPHASE 13 STEP 3.3 COMPLETED")


if __name__ == "__main__":
    main()
