from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from xgboost import XGBRegressor


ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

SPLIT_DIR = ROOT / "ml" / "training" / "splits"

ARTIFACT_DIR = (
    ROOT / "ml" / "artifacts" / "phase9_candidates"
)

RESULT_DIR = (
    ROOT / "ml" / "training" / "results" / "phase9"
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
        "dummy_median": DummyRegressor(
            strategy="median"
        ),

        "random_forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=42,
            n_jobs=-1,
        ),

        "extra_trees": ExtraTreesRegressor(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=42,
            n_jobs=-1,
        ),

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

    if not set(FEATURES + [TARGET]).issubset(frame.columns):
        raise ValueError(
            f"Required columns missing from {path}"
        )

    X = frame[FEATURES].copy()

    # Convert boolean features to numeric 0/1.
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


def evaluate_model(model, X, y):
    predictions = np.asarray(
        model.predict(X),
        dtype=float,
    )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Model produced non-finite predictions."
        )

    metrics = {
        "mae_hours": float(
            mean_absolute_error(y, predictions)
        ),
        "rmse_hours": float(
            np.sqrt(mean_squared_error(y, predictions))
        ),
        "median_absolute_error_hours": float(
            median_absolute_error(y, predictions)
        ),
        "r2": float(
            r2_score(y, predictions)
        ),
    }

    return metrics, predictions


def train_dataset(dataset, expected):
    print("\n" + "=" * 80)
    print("TRAINING DATASET:", dataset.upper())
    print("=" * 80)

    train_frame, X_train, y_train = load_partition(
        dataset,
        "train",
        expected["train"],
    )

    validation_frame, X_validation, y_validation = load_partition(
        dataset,
        "validation",
        expected["validation"],
    )

    print("Training records:", len(X_train))
    print("Validation records:", len(X_validation))
    print("Features:", len(FEATURES))

    print(
        "Training target median:",
        round(float(y_train.median()), 4),
        "hours",
    )

    print(
        "Training target mean:",
        round(float(y_train.mean()), 4),
        "hours",
    )

    output_dir = ARTIFACT_DIR / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    models = create_models()

    for model_name, estimator in models.items():
        print("\n" + "-" * 70)
        print("MODEL:", model_name)
        print("-" * 70)

        pipeline = Pipeline(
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

        start = time.perf_counter()

        # Fit imputation and model using training data only.
        pipeline.fit(X_train, y_train)

        training_seconds = time.perf_counter() - start

        # Validation data is used only for evaluation.
        metrics, predictions = evaluate_model(
            pipeline,
            X_validation,
            y_validation,
        )

        model_path = output_dir / f"{model_name}.joblib"

        joblib.dump(pipeline, model_path)

        row = {
            "dataset": dataset,
            "model": model_name,
            **metrics,
            "training_seconds": round(training_seconds, 3),
            "train_records": len(X_train),
            "validation_records": len(X_validation),
            "test_used": False,
            "model_file": str(model_path),
        }

        results.append(row)

        prediction_frame = pd.DataFrame({
            "source_record_id": validation_frame[
                "source_record_id"
            ],
            "split_timestamp": validation_frame[
                "split_timestamp"
            ],
            "actual_delivery_hours": y_validation,
            "predicted_delivery_hours": predictions,
            "residual_hours": (
                y_validation.to_numpy() - predictions
            ),
        })

        prediction_path = (
            output_dir / f"{model_name}_validation_predictions.csv"
        )

        prediction_frame.to_csv(
            prediction_path,
            index=False,
        )

        print("MAE:", round(metrics["mae_hours"], 4), "hours")
        print("RMSE:", round(metrics["rmse_hours"], 4), "hours")
        print(
            "Median absolute error:",
            round(metrics["median_absolute_error_hours"], 4),
            "hours",
        )
        print("R2:", round(metrics["r2"], 5))
        print("Training seconds:", round(training_seconds, 2))
        print("Saved model:", model_path)

    results_frame = pd.DataFrame(results)

    results_frame = results_frame.sort_values(
        by="mae_hours",
        ascending=True,
    ).reset_index(drop=True)

    result_dir = RESULT_DIR / dataset
    result_dir.mkdir(parents=True, exist_ok=True)

    results_csv = result_dir / "validation_model_metrics.csv"

    results_frame.to_csv(
        results_csv,
        index=False,
    )

    report = {
        "phase": 9,
        "dataset": dataset,
        "prediction_target": TARGET,
        "features": FEATURES,
        "training_records": len(X_train),
        "validation_records": len(X_validation),
        "test_used": False,
        "imputation": {
            "strategy": "median",
            "fit_on": "training_partition_only",
        },
        "selection_metric": "mae_hours",
        "models": results,
    }

    report_path = result_dir / "training_report.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("VALIDATION RESULTS:", dataset.upper())
    print("=" * 80)

    print(
        results_frame[
            [
                "model",
                "mae_hours",
                "rmse_hours",
                "median_absolute_error_hours",
                "r2",
            ]
        ].to_string(index=False)
    )

    print("\nMetrics CSV:", results_csv)
    print("Training report:", report_path)

    return results


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for dataset, expected in DATASETS.items():
        results = train_dataset(dataset, expected)
        all_results.extend(results)

    combined = pd.DataFrame(all_results)

    combined_path = (
        RESULT_DIR / "all_datasets_validation_metrics.csv"
    )

    combined.to_csv(combined_path, index=False)

    print("\n" + "=" * 80)
    print("PHASE 9 STEP 4 TRAINING COMPLETED")
    print("=" * 80)

    print("Candidate models trained:", len(all_results))
    print("Datasets trained:", len(DATASETS))
    print("Combined results:", combined_path)
    print("Test partitions used: NO")


if __name__ == "__main__":
    warnings.filterwarnings(
        "default",
        category=UserWarning,
    )

    main()
