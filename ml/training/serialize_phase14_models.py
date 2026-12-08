from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
import scipy

from importlib.metadata import version

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

VERSION = "1.0.0"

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

DATASETS = {
    "real_olist": {
        "artifact": (
            ROOT / "ml/artifacts/phase12_calibrated/"
            "real_olist/calibration_model.joblib"
        ),
        "train": (
            ROOT / "ml/training/splits/real_olist/train.csv"
        ),
        "target_transformation": "log1p",
        "dataset_reference": "real_olist_brazil",
    },
    "synthetic_india": {
        "artifact": (
            ROOT / "ml/artifacts/phase12_calibrated/"
            "synthetic_india/calibration_model.joblib"
        ),
        "train": (
            ROOT / "ml/training/splits/synthetic_india/train.csv"
        ),
        "target_transformation": "none",
        "dataset_reference": "synthetic_india",
    },
}

MANIFEST_PATH = (
    ROOT / "ml/training/results/phase12/"
    "phase12_calibration_manifest.json"
)

SELECTION_PATH = (
    ROOT / "ml/training/results/phase10/"
    "phase10_model_selection_manifest.json"
)

OUTPUT_ROOT = (
    ROOT / "ml/artifacts/phase14_serialized" / f"v{VERSION}"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return repr(value)


def main():
    print("=" * 85)
    print("PHASE 14.3 — VERSIONED MODEL SERIALIZATION")
    print("=" * 85)

    calibration_manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    selection_manifest = json.loads(
        SELECTION_PATH.read_text(encoding="utf-8")
    )

    dependencies = {
        "python": platform.python_version(),
        "joblib": joblib.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "xgboost": version("xgboost"),
        "shap": version("shap"),
    }

    deployment_manifest = {
        "phase": 14,
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prediction_scenario": "at_pickup_or_carrier_handover",
        "feature_names": FEATURES,
        "feature_count": len(FEATURES),
        "dependencies": dependencies,
        "datasets": {},
        "original_artifacts_modified": False,
        "test_partition_accessed": False,
        "calibration_data_accessed": False,
        "serialization_round_trip_verified": False,
    }

    for dataset, config in DATASETS.items():
        print("\n" + "-" * 85)
        print("DATASET:", dataset)

        source_path = config["artifact"]
        train_path = config["train"]

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        if not train_path.exists():
            raise FileNotFoundError(train_path)

        calibration_info = calibration_manifest["models"][dataset]
        selection_info = selection_manifest["selected_models"][dataset]

        if calibration_info["calibration_model_artifact"].replace(
            "\\", "/"
        ) != str(source_path.relative_to(ROOT)).replace("\\", "/"):
            raise ValueError(
                f"Calibration manifest artifact mismatch: {dataset}"
            )

        if calibration_info["target_transformation"] != (
            config["target_transformation"]
        ):
            raise ValueError(
                f"Target transformation mismatch: {dataset}"
            )

        quantile = float(
            calibration_info["absolute_error_quantile_hours"]
        )

        if not np.isfinite(quantile) or quantile <= 0:
            raise ValueError(f"Invalid conformal quantile: {dataset}")

        original_model = joblib.load(source_path)

        if list(original_model.feature_names_in_) != FEATURES:
            raise ValueError(
                f"Feature ordering mismatch: {dataset}"
            )

        if int(original_model.n_features_in_) != len(FEATURES):
            raise ValueError(
                f"Feature count mismatch: {dataset}"
            )

        train_sample = pd.read_csv(
            train_path,
            usecols=FEATURES,
            nrows=5,
        )

        if len(train_sample) != 5:
            raise ValueError(
                f"Could not obtain five smoke-test rows: {dataset}"
            )

        if list(train_sample.columns) != FEATURES:
            raise ValueError(
                f"Smoke-test feature order mismatch: {dataset}"
            )

        original_predictions = np.asarray(
            original_model.predict(train_sample),
            dtype=np.float64,
        )

        if not np.isfinite(original_predictions).all():
            raise ValueError(
                f"Original model returned non-finite predictions: {dataset}"
            )

        model_parameters = json_safe(
            original_model.get_params(deep=True)
        )

        metadata = {
            "model_name": "HistGradientBoostingRegressor",
            "model_version": VERSION,
            "dataset": dataset,
            "dataset_reference": config["dataset_reference"],
            "model_type": "regression",
            "prediction_target": "actual_delivery_hours",
            "prediction_scenario": "at_pickup_or_carrier_handover",
            "target_transformation": config["target_transformation"],
            "feature_names": FEATURES,
            "feature_count": len(FEATURES),
            "algorithm": "HistGradientBoostingRegressor",
            "hyperparameters": model_parameters,
            "training_partition_reference": str(
                train_path.relative_to(ROOT)
            ),
            "fit_records": calibration_info["fit_records"],
            "fit_start": calibration_info["fit_start"],
            "fit_end": calibration_info["fit_end"],
            "calibration_records": calibration_info["calibration_records"],
            "calibration_start": calibration_info["calibration_start"],
            "calibration_end": calibration_info["calibration_end"],
            "target_coverage": calibration_info["target_coverage"],
            "conformal_quantile_hours": quantile,
            "interval_method": "chronological_split_conformal",
            "selection_validation_metrics": selection_info[
                "validation_metrics"
            ],
            "dependencies": dependencies,
            "source_calibrated_artifact": str(
                source_path.relative_to(ROOT)
            ),
            "source_artifact_sha256": sha256(source_path),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "limitations": [
                "Prediction interval coverage is not guaranteed under temporal drift.",
                "Real Olist represents Brazilian carrier-to-customer transit duration.",
                "Synthetic India performance reflects simulated data assumptions.",
            ],
        }

        dataset_output = OUTPUT_ROOT / dataset
        dataset_output.mkdir(parents=True, exist_ok=True)

        bundle_path = dataset_output / "model_bundle.joblib"
        metadata_path = dataset_output / "model_metadata.json"

        bundle = {
            "model": original_model,
            "metadata": metadata,
        }

        joblib.dump(bundle, bundle_path, compress=3)

        metadata_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        loaded_bundle = joblib.load(bundle_path)

        loaded_model = loaded_bundle["model"]
        loaded_metadata = loaded_bundle["metadata"]

        reloaded_predictions = np.asarray(
            loaded_model.predict(train_sample),
            dtype=np.float64,
        )

        if not np.allclose(
            original_predictions,
            reloaded_predictions,
            rtol=0,
            atol=1e-10,
        ):
            raise ValueError(
                f"Serialization prediction mismatch: {dataset}"
            )

        if loaded_metadata["feature_names"] != FEATURES:
            raise ValueError(
                f"Serialized feature metadata mismatch: {dataset}"
            )

        if loaded_metadata["conformal_quantile_hours"] != quantile:
            raise ValueError(
                f"Serialized quantile mismatch: {dataset}"
            )

        lower = np.maximum(
            0.0,
            reloaded_predictions - quantile,
        )

        upper = reloaded_predictions + quantile

        if not (
            np.isfinite(lower).all()
            and np.isfinite(upper).all()
            and np.all(lower <= upper)
        ):
            raise ValueError(
                f"Invalid interval smoke test: {dataset}"
            )

        deployment_manifest["datasets"][dataset] = {
            "bundle": str(bundle_path.relative_to(ROOT)),
            "metadata": str(metadata_path.relative_to(ROOT)),
            "bundle_sha256": sha256(bundle_path),
            "metadata_sha256": sha256(metadata_path),
            "bundle_size_bytes": bundle_path.stat().st_size,
            "metadata_size_bytes": metadata_path.stat().st_size,
            "source_artifact_sha256": sha256(source_path),
            "feature_order_verified": True,
            "round_trip_predictions_identical": True,
            "prediction_smoke_test_rows": len(train_sample),
            "interval_smoke_test": "passed",
            "conformal_quantile_hours": quantile,
        }

        print("Source artifact:", source_path)
        print("Serialized bundle:", bundle_path)
        print("Metadata:", metadata_path)
        print("Feature order: PASSED")
        print("Prediction round-trip: PASSED")
        print("Interval smoke test: PASSED")
        print("Bundle SHA256:", sha256(bundle_path))

    deployment_manifest["serialization_round_trip_verified"] = True

    final_manifest_path = OUTPUT_ROOT / "deployment_manifest.json"

    final_manifest_path.write_text(
        json.dumps(deployment_manifest, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 85)
    print("PHASE 14.3 SERIALIZATION SUMMARY")
    print("=" * 85)
    print("Serialized datasets:", len(deployment_manifest["datasets"]))
    print("Feature count:", len(FEATURES))
    print("Round-trip verification: PASSED")
    print("Prediction interval smoke tests: PASSED")
    print("Original artifacts modified: NO")
    print("Independent test partition accessed: NO")
    print("Deployment manifest:", final_manifest_path)
    print("\nPHASE 14.3 SERIALIZATION COMPLETED")


if __name__ == "__main__":
    main()
