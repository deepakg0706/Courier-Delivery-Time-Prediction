from pathlib import Path
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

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
TIME_COLUMN = "split_timestamp"
RANDOM_SEED = 42
FOLDS = 3

DATASETS = {
    "real_olist": {
        "path": ROOT / "ml/training/splits/real_olist/train.csv",
        "transform": "log1p",
    },
    "synthetic_india": {
        "path": ROOT / "ml/training/splits/synthetic_india/train.csv",
        "transform": "none",
    },
}

# The baseline exactly matches the Phase 10 selected HGB settings.
# Five alternatives test a limited range of complexity and regularization.
CANDIDATES = {
    "baseline_phase10": {
        "learning_rate": 0.05,
        "max_iter": 250,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "max_depth": None,
    },
    "slower_more_iterations": {
        "learning_rate": 0.03,
        "max_iter": 400,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "max_depth": None,
    },
    "fewer_leaves_regularized": {
        "learning_rate": 0.05,
        "max_iter": 350,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 30,
        "l2_regularization": 5.0,
        "max_depth": None,
    },
    "larger_leaf_samples": {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 40,
        "l2_regularization": 5.0,
        "max_depth": None,
    },
    "higher_tree_complexity": {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "max_depth": None,
    },
    "faster_learning": {
        "learning_rate": 0.08,
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 2.0,
        "max_depth": None,
    },
}


def build_estimator(params, target_transform):
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            HistGradientBoostingRegressor(
                **params,
                early_stopping=False,
                random_state=RANDOM_SEED,
            ),
        ),
    ])

    if target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=True,
        )

    return pipeline


def calculate_metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "bias": float(np.mean(predicted - actual)),
    }


def main():
    started = time.time()
    fold_records = []
    dataset_checks = {}

    print("=" * 90)
    print("PHASE 13 STEP 3.2 — CHRONOLOGICAL OPTIMIZATION CV")
    print("=" * 90)
    print("Folds:", FOLDS)
    print("Candidates:", len(CANDIDATES))
    print("Validation/test/calibration access: NONE")
    print("Selected artifacts modified: NO")

    for dataset_name, config in DATASETS.items():
        print("\n" + "=" * 90)
        print("DATASET:", dataset_name.upper())
        print("=" * 90)

        df = pd.read_csv(config["path"])

        required = FEATURES + [TARGET, TIME_COLUMN]
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        timestamps = pd.to_datetime(df[TIME_COLUMN], errors="coerce")

        if timestamps.isna().any():
            raise ValueError("Invalid timestamps found.")

        if not timestamps.is_monotonic_increasing:
            raise ValueError(
                f"{dataset_name}: training rows are not chronologically sorted."
            )

        if (df[TARGET] <= 0).any():
            raise ValueError(
                f"{dataset_name}: target must be positive for this experiment."
            )

        X = df[FEATURES].copy()
        y = df[TARGET].astype(float).copy()

        if not np.isfinite(y.to_numpy()).all():
            raise ValueError("Non-finite target values found.")

        splitter = TimeSeriesSplit(n_splits=FOLDS)

        splits = list(splitter.split(X))

        print("Training rows:", len(df))
        print("First timestamp:", timestamps.iloc[0])
        print("Last timestamp:", timestamps.iloc[-1])
        print("Target transformation:", config["transform"])
        print("Chronological order: PASSED")

        fold_boundaries = []

        for fold_number, (train_idx, validation_idx) in enumerate(splits, start=1):
            train_end = timestamps.iloc[train_idx].max()
            validation_start = timestamps.iloc[validation_idx].min()
            validation_end = timestamps.iloc[validation_idx].max()

            if train_end >= validation_start:
                raise ValueError(
                    f"Fold {fold_number} is not strictly chronological."
                )

            fold_boundaries.append({
                "fold": fold_number,
                "train_rows": int(len(train_idx)),
                "validation_rows": int(len(validation_idx)),
                "train_end": str(train_end),
                "validation_start": str(validation_start),
                "validation_end": str(validation_end),
                "chronological_separation_passed": True,
            })

            print(
                f"Fold {fold_number}: "
                f"train={len(train_idx):,}, "
                f"validation={len(validation_idx):,}, "
                f"train_end={train_end}, "
                f"validation_start={validation_start}"
            )

        dataset_checks[dataset_name] = {
            "training_file": str(config["path"]),
            "training_rows": int(len(df)),
            "timestamp_column_used_only_for_ordering": TIME_COLUMN,
            "timestamp_sorted": True,
            "target_transformation": config["transform"],
            "fold_boundaries": fold_boundaries,
        }

        for candidate_name, params in CANDIDATES.items():
            print(f"\nCandidate: {candidate_name}")

            for fold_number, (train_idx, validation_idx) in enumerate(
                splits, start=1
            ):
                X_train = X.iloc[train_idx]
                y_train = y.iloc[train_idx]
                X_fold_validation = X.iloc[validation_idx]
                y_fold_validation = y.iloc[validation_idx]

                estimator = build_estimator(
                    params,
                    config["transform"],
                )

                fit_started = time.time()
                estimator.fit(X_train, y_train)
                fit_seconds = time.time() - fit_started

                predictions = estimator.predict(X_fold_validation)

                if not np.isfinite(predictions).all():
                    raise ValueError(
                        f"Non-finite predictions: {dataset_name}, "
                        f"{candidate_name}, fold {fold_number}"
                    )

                metrics = calculate_metrics(
                    y_fold_validation,
                    predictions,
                )

                record = {
                    "dataset": dataset_name,
                    "candidate": candidate_name,
                    "fold": fold_number,
                    "train_rows": int(len(train_idx)),
                    "validation_rows": int(len(validation_idx)),
                    "train_end": str(timestamps.iloc[train_idx].max()),
                    "validation_start": str(
                        timestamps.iloc[validation_idx].min()
                    ),
                    "fit_seconds": round(fit_seconds, 3),
                    **metrics,
                    **params,
                }

                fold_records.append(record)

                print(
                    f"  Fold {fold_number}: "
                    f"MAE={metrics['mae']:.4f}h | "
                    f"RMSE={metrics['rmse']:.4f}h | "
                    f"R2={metrics['r2']:.4f} | "
                    f"Bias={metrics['bias']:+.4f}h | "
                    f"Fit={fit_seconds:.1f}s"
                )

    fold_df = pd.DataFrame(fold_records)

    fold_path = OUTPUT / "phase13_optimization_cv_fold_metrics.csv"
    fold_df.to_csv(fold_path, index=False)

    metric_columns = ["mae", "rmse", "r2", "bias", "fit_seconds"]

    summary = (
        fold_df
        .groupby(["dataset", "candidate"], as_index=False)[metric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        "_".join(str(part) for part in column if str(part))
        if isinstance(column, tuple) else column
        for column in summary.columns
    ]

    summary_path = OUTPUT / "phase13_optimization_cv_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 90)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 90)

    for dataset_name in DATASETS:
        print("\n", dataset_name.upper())
        subset = summary[summary["dataset"] == dataset_name].copy()
        subset = subset.sort_values("mae_mean")

        print(
            subset[
                [
                    "candidate",
                    "mae_mean",
                    "mae_std",
                    "rmse_mean",
                    "rmse_std",
                    "r2_mean",
                    "bias_mean",
                    "fit_seconds_mean",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

    manifest = {
        "phase": 13,
        "step": "3.2",
        "experiment": "bounded expanding-window chronological cross-validation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "folds": FOLDS,
        "candidate_count": len(CANDIDATES),
        "candidates": CANDIDATES,
        "datasets": dataset_checks,
        "features": FEATURES,
        "target": TARGET,
        "target_transformations": {
            name: config["transform"]
            for name, config in DATASETS.items()
        },
        "validation_partition_accessed": False,
        "test_partition_accessed": False,
        "phase12_calibration_data_accessed": False,
        "phase10_selected_artifacts_modified": False,
        "phase12_calibrated_artifacts_modified": False,
        "phase13_explainability_outputs_modified": False,
        "imputation_fitted_inside_each_fold": True,
        "timestamp_used_as_model_feature": False,
        "fold_metrics_file": str(fold_path),
        "summary_file": str(summary_path),
        "elapsed_seconds": round(time.time() - started, 2),
        "selection_status": "No model automatically selected; review results first.",
    }

    manifest_path = OUTPUT / "phase13_optimization_cv_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 90)
    print("PHASE 13 STEP 3.2 EXPERIMENT COMPLETED")
    print("=" * 90)
    print("Fold metrics:", fold_path)
    print("Summary:", summary_path)
    print("Manifest:", manifest_path)
    print("Total fold evaluations:", len(fold_df))
    print("Elapsed seconds:", manifest["elapsed_seconds"])
    print("No model artifacts were saved or overwritten.")


if __name__ == "__main__":
    main()
