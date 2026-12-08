from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from numbers import Real
from typing import Any, Mapping

import math

import numpy as np
import pandas as pd

from app.services.model_registry import (
    EXPECTED_FEATURES,
    SUPPORTED_DATASETS,
    load_model_bundle,
)


OPTIONAL_MISSING_FEATURES = {
    "package_weight_kg",
    "package_volume_cm3",
    "purchase_to_carrier_hours",
}

BINARY_FEATURES = {
    "is_weekend",
    "is_cross_state",
}


@dataclass(frozen=True)
class DeliveryPrediction:
    dataset: str
    model_version: str
    predicted_delivery_hours: float
    lower_interval_hours: float
    upper_interval_hours: float
    expected_delivery_datetime: datetime
    interval_coverage: float
    interval_method: str
    prediction_target: str
    prediction_scenario: str
    limitations: tuple[str, ...]


def _validate_pickup_datetime(value: datetime) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError("pickup_datetime must be a datetime object.")

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(
            "pickup_datetime must include a timezone."
        )

    return value


def _validate_binary_feature(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        return float(value)

    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric_value = float(value)

        if math.isfinite(numeric_value) and numeric_value in (0.0, 1.0):
            return numeric_value

    raise ValueError(
        f"{name} must be a boolean or numeric 0/1 value."
    )


def _validate_feature_values(
    features: Mapping[str, Any],
) -> dict[str, float]:
    if not isinstance(features, Mapping):
        raise ValueError("features must be a mapping of feature names to values.")

    supplied_names = set(features.keys())
    expected_names = set(EXPECTED_FEATURES)

    missing_names = expected_names - supplied_names
    unexpected_names = supplied_names - expected_names

    if missing_names:
        raise ValueError(
            f"Missing required features: {sorted(missing_names)}"
        )

    if unexpected_names:
        raise ValueError(
            f"Unexpected features: {sorted(unexpected_names)}"
        )

    validated: dict[str, float] = {}

    for name in EXPECTED_FEATURES:
        value = features[name]

        if value is None:
            if name not in OPTIONAL_MISSING_FEATURES:
                raise ValueError(
                    f"{name} cannot be missing."
                )

            validated[name] = float("nan")
            continue

        if name in BINARY_FEATURES:
            validated[name] = _validate_binary_feature(name, value)
            continue

        if isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"{name} must be numeric, not boolean."
            )

        if not isinstance(value, (Real, np.integer, np.floating)):
            raise ValueError(
                f"{name} must be a numeric value or an allowed None."
            )

        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            raise ValueError(
                f"{name} must be finite. Use None only for documented "
                "optional missing features."
            )

        validated[name] = numeric_value

    if validated["item_count"] <= 0:
        raise ValueError("item_count must be greater than zero.")

    if not validated["item_count"].is_integer():
        raise ValueError("item_count must be a whole number.")

    weight = validated["package_weight_kg"]
    if not math.isnan(weight) and weight < 0:
        raise ValueError("package_weight_kg cannot be negative.")

    volume = validated["package_volume_cm3"]
    if not math.isnan(volume) and volume <= 0:
        raise ValueError("package_volume_cm3 must be positive when provided.")

    cyclic_features = (
        "pickup_hour_sin",
        "pickup_hour_cos",
        "pickup_day_of_week_sin",
        "pickup_day_of_week_cos",
    )

    for name in cyclic_features:
        if not -1.000001 <= validated[name] <= 1.000001:
            raise ValueError(f"{name} must be between -1 and 1.")

    purchase_duration = validated["purchase_to_carrier_hours"]
    if not math.isnan(purchase_duration) and purchase_duration < 0:
        raise ValueError(
            "purchase_to_carrier_hours cannot be negative."
        )

    return validated


def engineer_pickup_time_features(
    pickup_datetime: datetime,
) -> dict[str, float]:
    """
    Generate the four calendar features using the exact Phase 8 formulas.

    Python weekday numbering is Monday=0 through Sunday=6.
    The supplied datetime must already represent the intended local
    pickup/handover time for the relevant operating location.
    """
    pickup_datetime = _validate_pickup_datetime(pickup_datetime)

    hour = pickup_datetime.hour
    weekday = pickup_datetime.weekday()

    return {
        "pickup_hour_sin": float(
            np.sin(2 * np.pi * hour / 24)
        ),
        "pickup_hour_cos": float(
            np.cos(2 * np.pi * hour / 24)
        ),
        "pickup_day_of_week_sin": float(
            np.sin(2 * np.pi * weekday / 7)
        ),
        "pickup_day_of_week_cos": float(
            np.cos(2 * np.pi * weekday / 7)
        ),
    }


def predict_delivery(
    dataset: str,
    features: Mapping[str, Any],
    pickup_datetime: datetime,
) -> DeliveryPrediction:
    """
    Predict delivery duration using a serialized Phase 14 calibrated model.

    All ten model features must be supplied in their engineered form.
    The pickup datetime is used only to calculate the expected delivery
    datetime; it is not used to fill or replace feature values.
    """
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. "
            f"Supported datasets: {SUPPORTED_DATASETS}"
        )

    pickup_datetime = _validate_pickup_datetime(pickup_datetime)
    validated_features = _validate_feature_values(features)

    # Explicitly preserve the exact training feature order.
    input_frame = pd.DataFrame(
        [[validated_features[name] for name in EXPECTED_FEATURES]],
        columns=EXPECTED_FEATURES,
        dtype="float64",
    )

    loaded = load_model_bundle(dataset)

    prediction_values = loaded.model.predict(input_frame)
    predicted_hours = float(np.asarray(prediction_values).reshape(-1)[0])

    if not math.isfinite(predicted_hours):
        raise RuntimeError("The model returned a non-finite prediction.")

    if predicted_hours < 0:
        raise RuntimeError(
            "The model returned a negative delivery duration."
        )

    quantile_hours = float(loaded.conformal_quantile_hours)

    if not math.isfinite(quantile_hours) or quantile_hours <= 0:
        raise RuntimeError(
            "The loaded model has an invalid conformal quantile."
        )

    lower_hours = max(0.0, predicted_hours - quantile_hours)
    upper_hours = predicted_hours + quantile_hours

    expected_delivery = pickup_datetime + timedelta(
        hours=predicted_hours
    )

    metadata = loaded.metadata

    return DeliveryPrediction(
        dataset=dataset,
        model_version=str(metadata["model_version"]),
        predicted_delivery_hours=predicted_hours,
        lower_interval_hours=lower_hours,
        upper_interval_hours=upper_hours,
        expected_delivery_datetime=expected_delivery,
        interval_coverage=float(metadata["target_coverage"]),
        interval_method=str(metadata["interval_method"]),
        prediction_target=str(metadata["prediction_target"]),
        prediction_scenario=str(metadata["prediction_scenario"]),
        limitations=tuple(metadata.get("limitations", [])),
    )
