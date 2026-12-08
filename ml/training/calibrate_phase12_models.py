from pathlib import Path
from math import ceil
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

SPLIT_ROOT = ROOT / "ml" / "training" / "splits"
ARTIFACT_ROOT = ROOT / "ml" / "artifacts" / "phase12_calibrated"
RESULT_ROOT = ROOT / "ml" / "training" / "results" / "phase12"

ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
RESULT_ROOT.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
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

CONFIG = {
    "real_olist": {
        "artifact": (
            ROOT / "ml" / "artifacts" / "phase10_selected"
            / "real_olist" / "hist_gradient_boosting_log_target.joblib"
        ),
        "source_label": "real_olist_brazil",
        "target_transform": "log1p",
    },
    "synthetic_india": {
        "artifact": (
            ROOT / "ml" / "artifacts" / "phase10_selected"
            / "synthetic_india" / "hist_gradient_boosting.joblib"
        ),
        "source_label": "synthetic_india",
        "target_transform": "none",
    },
}

COVERAGE = 0.90
FIT_FRACTION = 0.80

manifest = {
    "phase": 12,
    "step": 3,
    "method": "chronological_split_conformal_prediction",
    "target_coverage": COVERAGE,
    "training_partition_fit_fraction": FIT_FRACTION,
    "calibration_source": "later portion of original training partition",
    "validation_used": False,
    "test_used": False,
    "models": {},
}

for dataset, config in CONFIG.items():
    print("\n" + "=" * 85)
    print("CALIBRATING:", dataset.upper())
    print("=" * 85)

    train_path = SPLIT_ROOT / dataset / "train.csv"
    source_model_path = config["artifact"]

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not source_model_path.exists():
        raise FileNotFoundError(source_model_path)

    frame = pd.read_csv(train_path)

    required_columns = (
        FEATURE_COLUMNS
        + [
            "dataset_source",
            "source_record_id",
            "actual_delivery_hours",
            "split_timestamp",
        ]
    )

    missing = sorted(set(required_columns) - set(frame.columns))

    if missing:
        raise AssertionError(
            f"{dataset}: missing required columns: {missing}"
        )

    if len(frame) < 100:
        raise AssertionError(
            f"{dataset}: insufficient training records"
        )

    if frame["source_record_id"].duplicated().any():
        raise AssertionError(
            f"{dataset}: duplicate source record IDs"
        )

    if not (frame["dataset_source"] == config["source_label"]).all():
        raise AssertionError(
            f"{dataset}: unexpected source label"
        )

    frame["split_timestamp"] = pd.to_datetime(
        frame["split_timestamp"],
        errors="raise",
    )

    frame = frame.sort_values(
        ["split_timestamp", "source_record_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    if frame[FEATURE_COLUMNS].select_dtypes(
        include="number"
    ).isin([np.inf, -np.inf]).any().any():
        raise AssertionError(
            f"{dataset}: infinite numeric feature detected"
        )

    target = pd.to_numeric(
        frame["actual_delivery_hours"],
        errors="raise",
    )

    if not np.isfinite(target).all() or (target <= 0).any():
        raise AssertionError(
            f"{dataset}: invalid target values"
        )

    # Select a chronological boundary near the 80% row position.
    proposed_position = int(len(frame) * FIT_FRACTION)
    proposed_position = min(
        max(proposed_position, 1),
        len(frame) - 1,
    )

    boundary_timestamp = frame.loc[
        proposed_position, "split_timestamp"
    ]

    fit_frame = frame[
        frame["split_timestamp"] < boundary_timestamp
    ].copy()

    calibration_frame = frame[
        frame["split_timestamp"] >= boundary_timestamp
    ].copy()

    if len(fit_frame) == 0 or len(calibration_frame) == 0:
        raise AssertionError(
            f"{dataset}: chronological partition is empty"
        )

    if (
        fit_frame["split_timestamp"].max()
        >= calibration_frame["split_timestamp"].min()
    ):
        raise AssertionError(
            f"{dataset}: chronological separation failed"
        )

    print("Total original training records:", len(frame))
    print("Model-fit records:", len(fit_frame))
    print("Calibration records:", len(calibration_frame))
    print(
        "Fit period:",
        fit_frame["split_timestamp"].min(),
        "to",
        fit_frame["split_timestamp"].max(),
    )
    print(
        "Calibration period:",
        calibration_frame["split_timestamp"].min(),
        "to",
        calibration_frame["split_timestamp"].max(),
    )

    # Clone preserves model configuration but not learned parameters.
    selected_model = joblib.load(source_model_path)
    calibration_model = clone(selected_model)

    X_fit = fit_frame[FEATURE_COLUMNS]
    y_fit = fit_frame["actual_delivery_hours"].astype(float)

    X_calibration = calibration_frame[FEATURE_COLUMNS]
    y_calibration = calibration_frame[
        "actual_delivery_hours"
    ].to_numpy(dtype=float)

    print("\nFitting separate calibration model...")
    calibration_model.fit(X_fit, y_fit)

    predictions = np.asarray(
        calibration_model.predict(X_calibration),
        dtype=float,
    )

    if not np.isfinite(predictions).all():
        raise AssertionError(
            f"{dataset}: non-finite calibration predictions"
        )

    signed_errors = predictions - y_calibration
    absolute_errors = np.abs(signed_errors)

    n = len(absolute_errors)

    # Finite-sample split-conformal order statistic.
    order_index = ceil((n + 1) * COVERAGE)

    if order_index > n:
        raise AssertionError(
            f"{dataset}: insufficient calibration records "
            "for the requested coverage"
        )

    sorted_errors = np.sort(absolute_errors)
    quantile = float(sorted_errors[order_index - 1])

    residual_output = pd.DataFrame({
        "dataset": dataset,
        "source_record_id": calibration_frame[
            "source_record_id"
        ].to_numpy(),
        "split_timestamp": calibration_frame[
            "split_timestamp"
        ].astype(str).to_numpy(),
        "actual_hours": y_calibration,
        "predicted_hours": predictions,
        "signed_error_hours": signed_errors,
        "absolute_error_hours": absolute_errors,
    })

    residual_path = (
        RESULT_ROOT / f"{dataset}_calibration_residuals.csv"
    )

    residual_output.to_csv(
        residual_path,
        index=False,
    )

    artifact_path = (
        ARTIFACT_ROOT / dataset / "calibration_model.joblib"
    )

    artifact_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        calibration_model,
        artifact_path,
        compress=3,
    )

    # Reopen only the saved calibration artifact for a smoke test.
    saved_model = joblib.load(artifact_path)

    smoke_predictions = np.asarray(
        saved_model.predict(X_calibration.iloc[:5]),
        dtype=float,
    )

    if (
        len(smoke_predictions) != min(5, len(X_calibration))
        or not np.isfinite(smoke_predictions).all()
    ):
        raise AssertionError(
            f"{dataset}: saved model smoke test failed"
        )

    model_info = {
        "source_selected_model": str(
            source_model_path.relative_to(ROOT)
        ),
        "calibration_model_artifact": str(
            artifact_path.relative_to(ROOT)
        ),
        "calibration_residual_file": str(
            residual_path.relative_to(ROOT)
        ),
        "target_transformation": config["target_transform"],
        "fit_records": int(len(fit_frame)),
        "calibration_records": int(n),
        "fit_start": str(fit_frame["split_timestamp"].min()),
        "fit_end": str(fit_frame["split_timestamp"].max()),
        "calibration_start": str(
            calibration_frame["split_timestamp"].min()
        ),
        "calibration_end": str(
            calibration_frame["split_timestamp"].max()
        ),
        "target_coverage": COVERAGE,
        "conformal_order_index_one_based": int(order_index),
        "absolute_error_quantile_hours": quantile,
        "calibration_absolute_error_median_hours": float(
            np.median(absolute_errors)
        ),
        "calibration_absolute_error_mean_hours": float(
            np.mean(absolute_errors)
        ),
        "calibration_absolute_error_p90_hours": float(
            np.quantile(absolute_errors, 0.90)
        ),
        "negative_calibration_prediction_count": int(
            np.sum(predictions < 0)
        ),
        "saved_model_smoke_test": "passed",
    }

    manifest["models"][dataset] = model_info

    print("\nCALIBRATION RESULTS")
    print("Model-fit records:", len(fit_frame))
    print("Calibration records:", n)
    print("90% conformal order index:", order_index)
    print("90% absolute-error quantile:", f"{quantile:.4f} hours")
    print(
        "Calibration median absolute error:",
        f"{np.median(absolute_errors):.4f} hours",
    )
    print(
        "Calibration P90 absolute error:",
        f"{np.quantile(absolute_errors, 0.90):.4f} hours",
    )
    print("Saved calibration model:", artifact_path)
    print("Saved residuals:", residual_path)
    print("Saved model smoke test: PASSED")

manifest_path = RESULT_ROOT / "phase12_calibration_manifest.json"

manifest_path.write_text(
    json.dumps(manifest, indent=4),
    encoding="utf-8",
)

# Validate manifest and artifacts without accessing validation or test data.
loaded = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

assert len(loaded["models"]) == 2

for dataset, info in loaded["models"].items():
    artifact = ROOT / info["calibration_model_artifact"]
    residuals = ROOT / info["calibration_residual_file"]

    assert artifact.exists() and artifact.stat().st_size > 0
    assert residuals.exists() and residuals.stat().st_size > 0
    assert info["calibration_records"] > 0
    assert info["absolute_error_quantile_hours"] >= 0

print("\n" + "=" * 85)
print("PHASE 12 STEP 3 COMPLETED")
print("=" * 85)
print("Calibration models created: 2")
print("Calibration residual files created: 2")
print("Finite-sample conformal quantiles: PASSED")
print("Chronological separation: PASSED")
print("Original selected artifacts modified: NO")
print("Validation data used: NO")
print("Independent test data used: NO")
print("Model smoke tests: PASSED")
print("Manifest:", manifest_path)
