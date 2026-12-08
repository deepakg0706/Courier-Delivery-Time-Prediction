from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

from xgboost import XGBRegressor


ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

SPLIT_DIR = ROOT / "ml" / "training" / "splits"

OUTPUT_DIR = (
    ROOT / "ml" / "artifacts" / "phase10_log_target"
)

RESULT_DIR = (
    ROOT / "ml" / "training" / "results" / "phase10"
)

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

DATASETS = {
    "real_olist": {
        "train": 67505,
        "validation": 14466,
    },
    "synthetic_india": {
        "train": 35000,
        "validation": 7500,
    },
}


def create_models():
    return {
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        ),

        "xgboost": XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        ),
    }


def load_partition(dataset, partition, expected_rows):
    path = SPLIT_DIR / dataset / f"{partition}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    if len(frame) != expected_rows:
        raise ValueError(
            f"{dataset}/{partition}: expected "
            f"{expected_rows} rows, found {len(frame)}"
        )

    required = FEATURES + [TARGET]

    if not set(required).issubset(frame.columns):
        raise ValueError(
            f"Required columns missing from {path}"
        )

    X = frame[FEATURES].copy()

    for column in ["is_weekend", "is_cross_state"]:
        X[column] = X[column].astype(float)

    X = X.astype(float)

    if np.isinf(X.to_numpy()).any():
        raise ValueError(
            f"Infinite feature values found in {path}"
        )

    y = frame[TARGET].astype(float)

    if y.isna().any() or not np.isfinite(y).all():
        raise ValueError(
            f"Invalid target values found in {path}"
        )

    if (y <= 0).any():
        raise ValueError(
            f"Non-positive target values found in {path}"
        )

    return frame, X, y


def calculate_metrics(actual, predicted):
    return {
        "mae_hours": float(
            mean_absolute_error(actual, predicted)
        ),
        "rmse_hours": float(
            np.sqrt(
                mean_squared_error(actual, predicted)
            )
        ),
        "median_absolute_error_hours": float(
            median_absolute_error(actual, predicted)
        ),
        "r2": float(
            r2_score(actual, predicted)
        ),
        "negative_prediction_count": int(
            (predicted < 0).sum()
        ),
    }


def train_dataset(dataset, expected):
    print("\n" + "=" * 85)
    print("LOG-TARGET TRAINING:", dataset.upper())
    print("=" * 85)

    train_frame, X_train, y_train = load_partition(
        dataset,
        "train",
        expected["train"],
    )

    validation_frame, X_validation, y_validation = (
        load_partition(
            dataset,
            "validation",
            expected["validation"],
        )
    )

    if (
        train_frame["split_timestamp"].max()
        >= validation_frame["split_timestamp"].min()
    ):
        raise ValueError(
            "Chronological split separation failed."
        )

    print("Training records:", len(X_train))
    print("Validation records:", len(X_validation))
    print("Training target median:", round(float(y_train.median()), 4))
    print("Training target mean:", round(float(y_train.mean()), 4))
    print("Target transformation: log1p")
    print("Prediction inverse transformation: expm1")

    output_dir = OUTPUT_DIR / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    prediction_frames = []

    for model_name, estimator in create_models().items():
        print("\n" + "-" * 75)
        print("MODEL:", model_name)
        print("-" * 75)

        base_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median"),
                ),
                (
                    "model",
                    estimator,
                ),
            ]
        )

        model = TransformedTargetRegressor(
            regressor=base_pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=True,
        )

        start = time.perf_counter()

        # The transformation and model are fitted using
        # training targets only.
        model.fit(X_train, y_train)

        training_seconds = time.perf_counter() - start

        # Evaluate in original delivery-hour units.
        predictions = np.asarray(
            model.predict(X_validation),
            dtype=float,
        )

        if not np.isfinite(predictions).all():
            raise ValueError(
                f"{model_name} generated non-finite predictions."
            )

        metrics = calculate_metrics(
            y_validation.to_numpy(),
            predictions,
        )

        model_path = (
            output_dir / f"{model_name}_log_target.joblib"
        )

        joblib.dump(model, model_path)

        row = {
            "dataset": dataset,
            "model": model_name,
            "target_transformation": "log1p_expm1",
            **metrics,
            "training_seconds": round(training_seconds, 3),
            "train_records": len(X_train),
            "validation_records": len(X_validation),
            "test_used": False,
            "model_file": str(model_path),
        }

        results.append(row)

        prediction_frame = pd.DataFrame({
            "dataset": dataset,
            "model": model_name,
            "source_record_id": validation_frame[
                "source_record_id"
            ].to_numpy(),
            "split_timestamp": validation_frame[
                "split_timestamp"
            ].to_numpy(),
            "actual_hours": y_validation.to_numpy(),
            "predicted_hours": predictions,
        })

        prediction_frame["signed_error_hours"] = (
            prediction_frame["actual_hours"]
            - prediction_frame["predicted_hours"]
        )

        prediction_frame["absolute_error_hours"] = (
            prediction_frame["signed_error_hours"].abs()
        )

        prediction_frames.append(prediction_frame)

        prediction_path = (
            output_dir
            / f"{model_name}_log_target_validation_predictions.csv"
        )

        prediction_frame.to_csv(
            prediction_path,
            index=False,
        )

        print("MAE:", round(metrics["mae_hours"], 4), "hours")
        print("RMSE:", round(metrics["rmse_hours"], 4), "hours")
        print(
            "Median AE:",
            round(metrics["median_absolute_error_hours"], 4),
            "hours",
        )
        print("R2:", round(metrics["r2"], 5))
        print(
            "Negative predictions:",
            metrics["negative_prediction_count"],
        )
        print("Training seconds:", round(training_seconds, 2))
        print("Saved model:", model_path)

    result_frame = pd.DataFrame(results)

    result_frame = result_frame.sort_values(
        "mae_hours"
    ).reset_index(drop=True)

    metrics_path = (
        RESULT_DIR / f"{dataset}_log_target_metrics.csv"
    )

    result_frame.to_csv(metrics_path, index=False)

    combined_predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    predictions_path = (
        RESULT_DIR / f"{dataset}_log_target_validation_residuals.csv"
    )

    combined_predictions.to_csv(
        predictions_path,
        index=False,
    )

    print("\nLOG-TARGET VALIDATION RESULTS")
    print(
        result_frame[
            [
                "model",
                "mae_hours",
                "rmse_hours",
                "median_absolute_error_hours",
                "r2",
                "negative_prediction_count",
            ]
        ].to_string(index=False)
    )

    print("Metrics:", metrics_path)
    print("Validation predictions:", predictions_path)

    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for dataset, expected in DATASETS.items():
        all_results.extend(
            train_dataset(dataset, expected)
        )

    combined = pd.DataFrame(all_results)

    combined_path = (
        RESULT_DIR / "all_datasets_log_target_metrics.csv"
    )

    combined.to_csv(combined_path, index=False)

    manifest = {
        "phase": 10,
        "step": 5,
        "experiment": "log_transformed_target",
        "target": TARGET,
        "transformation": "log1p",
        "inverse_transformation": "expm1",
        "features": FEATURES,
        "models": [
            "hist_gradient_boosting",
            "xgboost",
        ],
        "datasets": list(DATASETS),
        "training_partition_only_for_fit": True,
        "validation_partition_used_for_evaluation": True,
        "test_partitions_used": False,
        "total_model_evaluations": len(all_results),
        "combined_metrics": str(combined_path),
    }

    manifest_path = (
        RESULT_DIR / "log_target_experiment_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    assert len(combined) == 4
    assert combined["test_used"].eq(False).all()
    assert combined["mae_hours"].notna().all()
    assert combined["rmse_hours"].notna().all()
    assert combined["r2"].notna().all()

    print("\n" + "=" * 85)
    print("PHASE 10 STEP 5 COMPLETED")
    print("=" * 85)
    print("Models trained:", len(combined))
    print("Datasets:", len(DATASETS))
    print("Combined metrics:", combined_path)
    print("Experiment manifest:", manifest_path)
    print("Test partitions used: NO")
    print("Log-target experiment validation: PASSED")


if __name__ == "__main__":
    main()
