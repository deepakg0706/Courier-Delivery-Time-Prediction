from datetime import datetime, timezone
import math

import numpy as np
import pytest

from app.services.model_registry import EXPECTED_FEATURES
from app.services.prediction_service import (
    _validate_binary_feature,
    _validate_feature_values,
    _validate_pickup_datetime,
    engineer_pickup_time_features,
)


def valid_features():
    return {
        "item_count": 2,
        "package_weight_kg": 1.5,
        "package_volume_cm3": 1200,
        "pickup_hour_sin": 0.5,
        "pickup_hour_cos": 0.5,
        "pickup_day_of_week_sin": 0.5,
        "pickup_day_of_week_cos": 0.5,
        "is_weekend": False,
        "is_cross_state": True,
        "purchase_to_carrier_hours": 2.0,
    }


def test_valid_features_are_accepted():
    result = _validate_feature_values(valid_features())

    assert list(result.keys()) == EXPECTED_FEATURES
    assert result["item_count"] == 2.0
    assert result["is_weekend"] == 0.0
    assert result["is_cross_state"] == 1.0


def test_documented_optional_features_can_be_missing():
    features = valid_features()
    features["package_weight_kg"] = None
    features["package_volume_cm3"] = None
    features["purchase_to_carrier_hours"] = None

    result = _validate_feature_values(features)

    assert math.isnan(result["package_weight_kg"])
    assert math.isnan(result["package_volume_cm3"])
    assert math.isnan(result["purchase_to_carrier_hours"])


def test_missing_required_feature_is_rejected():
    features = valid_features()
    del features["item_count"]

    with pytest.raises(ValueError, match="Missing required features"):
        _validate_feature_values(features)


def test_unexpected_feature_is_rejected():
    features = valid_features()
    features["unexpected_feature"] = 1

    with pytest.raises(ValueError, match="Unexpected features"):
        _validate_feature_values(features)


def test_non_mapping_features_are_rejected():
    with pytest.raises(ValueError, match="mapping"):
        _validate_feature_values(None)


def test_required_feature_cannot_be_missing():
    features = valid_features()
    features["item_count"] = None

    with pytest.raises(ValueError, match="cannot be missing"):
        _validate_feature_values(features)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numeric_features_are_rejected(value):
    features = valid_features()
    features["package_weight_kg"] = value

    with pytest.raises(ValueError, match="must be finite"):
        _validate_feature_values(features)


def test_boolean_is_rejected_for_numeric_feature():
    features = valid_features()
    features["item_count"] = True

    with pytest.raises(ValueError, match="not boolean"):
        _validate_feature_values(features)


@pytest.mark.parametrize("value", [0, 1, 0.0, 1.0, True, False, np.bool_(True)])
def test_binary_features_accept_boolean_and_zero_one(value):
    result = _validate_binary_feature("is_weekend", value)

    assert result in (0.0, 1.0)


@pytest.mark.parametrize("value", [2, -1, 0.5, float("nan"), "yes"])
def test_binary_features_reject_invalid_values(value):
    with pytest.raises(ValueError, match="boolean or numeric 0/1"):
        _validate_binary_feature("is_weekend", value)


@pytest.mark.parametrize("value", [0, -1, 1.5])
def test_item_count_must_be_positive_whole_number(value):
    features = valid_features()
    features["item_count"] = value

    with pytest.raises(ValueError):
        _validate_feature_values(features)


def test_negative_package_weight_is_rejected():
    features = valid_features()
    features["package_weight_kg"] = -0.1

    with pytest.raises(ValueError, match="cannot be negative"):
        _validate_feature_values(features)


def test_zero_package_volume_is_rejected():
    features = valid_features()
    features["package_volume_cm3"] = 0

    with pytest.raises(ValueError, match="must be positive"):
        _validate_feature_values(features)


def test_cyclic_features_must_be_between_minus_one_and_one():
    features = valid_features()
    features["pickup_hour_sin"] = 1.5

    with pytest.raises(ValueError, match="between -1 and 1"):
        _validate_feature_values(features)


def test_negative_purchase_duration_is_rejected():
    features = valid_features()
    features["purchase_to_carrier_hours"] = -1

    with pytest.raises(ValueError, match="cannot be negative"):
        _validate_feature_values(features)


def test_timezone_aware_pickup_datetime_is_accepted():
    value = datetime(2026, 12, 7, 14, tzinfo=timezone.utc)

    assert _validate_pickup_datetime(value) == value


def test_naive_pickup_datetime_is_rejected():
    with pytest.raises(ValueError, match="timezone"):
        _validate_pickup_datetime(datetime(2026, 12, 7, 14))


def test_non_datetime_pickup_value_is_rejected():
    with pytest.raises(ValueError, match="datetime object"):
        _validate_pickup_datetime("2026-12-07")


def test_pickup_time_features_follow_calendar_formulas():
    value = datetime(2026, 12, 7, 14, tzinfo=timezone.utc)

    result = engineer_pickup_time_features(value)

    assert result["pickup_hour_sin"] == pytest.approx(
        np.sin(2 * np.pi * 14 / 24)
    )
    assert result["pickup_hour_cos"] == pytest.approx(
        np.cos(2 * np.pi * 14 / 24)
    )
    assert result["pickup_day_of_week_sin"] == pytest.approx(0.0)
    assert result["pickup_day_of_week_cos"] == pytest.approx(1.0)
