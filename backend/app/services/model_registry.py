import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[3]

BUNDLE_ROOT = (
    PROJECT_ROOT
    / "ml"
    / "artifacts"
    / "phase14_serialized"
    / "v1.0.0"
)

EXPECTED_FEATURES = [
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

SUPPORTED_DATASETS = ("real_olist", "synthetic_india")


@dataclass(frozen=True)
class LoadedModel:
    dataset: str
    model: Any
    metadata: dict[str, Any]
    conformal_quantile_hours: float
    bundle_path: Path


def _validate_bundle(
    dataset: str,
    bundle: Any,
    external_metadata: dict[str, Any],
    bundle_path: Path,
) -> LoadedModel:

    if not isinstance(bundle, dict):
        raise ValueError(f"{dataset}: bundle must be a dictionary.")

    if "model" not in bundle or "metadata" not in bundle:
        raise ValueError(f"{dataset}: required bundle keys are missing.")

    model = bundle["model"]
    metadata = bundle["metadata"]

    if not callable(getattr(model, "predict", None)):
        raise ValueError(f"{dataset}: model does not provide predict().")

    if not isinstance(metadata, dict):
        raise ValueError(f"{dataset}: embedded metadata is invalid.")

    if metadata.get("dataset") != dataset:
        raise ValueError(f"{dataset}: dataset metadata mismatch.")

    if external_metadata.get("dataset") != dataset:
        raise ValueError(f"{dataset}: external metadata mismatch.")

    if metadata.get("model_version") != "1.0.0":
        raise ValueError(f"{dataset}: unexpected model version.")

    if metadata.get("prediction_target") != "actual_delivery_hours":
        raise ValueError(f"{dataset}: unexpected prediction target.")

    if metadata.get("prediction_scenario") != (
        "at_pickup_or_carrier_handover"
    ):
        raise ValueError(f"{dataset}: unexpected prediction scenario.")

    features = metadata.get("feature_names")

    if features != EXPECTED_FEATURES:
        raise ValueError(f"{dataset}: model feature order mismatch.")

    if external_metadata.get("feature_names") != EXPECTED_FEATURES:
        raise ValueError(f"{dataset}: external feature order mismatch.")

    quantile = metadata.get("conformal_quantile_hours")

    if not isinstance(quantile, (int, float)):
        raise ValueError(f"{dataset}: conformal quantile is invalid.")

    quantile = float(quantile)

    if not math.isfinite(quantile) or quantile <= 0:
        raise ValueError(f"{dataset}: conformal quantile must be positive.")

    external_quantile = external_metadata.get(
        "conformal_quantile_hours"
    )

    if not isinstance(external_quantile, (int, float)):
        raise ValueError(f"{dataset}: external quantile is invalid.")

    if not math.isclose(
        quantile,
        float(external_quantile),
        rel_tol=0,
        abs_tol=1e-10,
    ):
        raise ValueError(f"{dataset}: quantile metadata mismatch.")

    if not math.isclose(
        float(metadata.get("target_coverage", 0)),
        0.90,
        rel_tol=0,
        abs_tol=1e-9,
    ):
        raise ValueError(f"{dataset}: unexpected target coverage.")

    return LoadedModel(
        dataset=dataset,
        model=model,
        metadata=metadata,
        conformal_quantile_hours=quantile,
        bundle_path=bundle_path,
    )


@lru_cache(maxsize=2)
def load_model_bundle(dataset: str) -> LoadedModel:
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. "
            f"Supported datasets: {SUPPORTED_DATASETS}"
        )

    dataset_folder = BUNDLE_ROOT / dataset

    bundle_path = dataset_folder / "model_bundle.joblib"
    metadata_path = dataset_folder / "model_metadata.json"

    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Model bundle not found: {bundle_path}"
        )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Model metadata not found: {metadata_path}"
        )

    # Only load locally generated, trusted project artifacts.
    bundle = joblib.load(bundle_path)

    external_metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    return _validate_bundle(
        dataset=dataset,
        bundle=bundle,
        external_metadata=external_metadata,
        bundle_path=bundle_path,
    )


def load_all_models() -> dict[str, LoadedModel]:
    return {
        dataset: load_model_bundle(dataset)
        for dataset in SUPPORTED_DATASETS
    }
