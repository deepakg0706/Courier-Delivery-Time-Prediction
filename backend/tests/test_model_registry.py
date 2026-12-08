from pathlib import Path

import pytest

from app.services.model_registry import (
    EXPECTED_FEATURES,
    LoadedModel,
    _validate_bundle,
)


class DummyModel:
    def predict(self, values):
        return [1.0]


def valid_bundle_parts(dataset="synthetic_india"):
    quantile = 38.7377689327123

    metadata = {
        "dataset": dataset,
        "model_version": "1.0.0",
        "prediction_target": "actual_delivery_hours",
        "prediction_scenario": "at_pickup_or_carrier_handover",
        "feature_names": EXPECTED_FEATURES.copy(),
        "conformal_quantile_hours": quantile,
        "target_coverage": 0.90,
    }

    external_metadata = {
        "dataset": dataset,
        "feature_names": EXPECTED_FEATURES.copy(),
        "conformal_quantile_hours": quantile,
    }

    bundle = {
        "model": DummyModel(),
        "metadata": metadata.copy(),
    }

    return bundle, external_metadata


def test_valid_model_bundle_is_accepted():
    bundle, external = valid_bundle_parts()

    result = _validate_bundle(
        "synthetic_india",
        bundle,
        external,
        Path("test-model.joblib"),
    )

    assert isinstance(result, LoadedModel)
    assert result.dataset == "synthetic_india"
    assert result.conformal_quantile_hours == pytest.approx(
        38.7377689327123
    )
    assert result.model.predict([[1]]) == [1.0]


def test_non_dictionary_bundle_is_rejected():
    _, external = valid_bundle_parts()

    with pytest.raises(ValueError, match="dictionary"):
        _validate_bundle(
            "synthetic_india",
            [],
            external,
            Path("invalid.joblib"),
        )


def test_missing_required_bundle_keys_are_rejected():
    _, external = valid_bundle_parts()

    with pytest.raises(ValueError, match="required bundle keys"):
        _validate_bundle(
            "synthetic_india",
            {"model": DummyModel()},
            external,
            Path("invalid.joblib"),
        )


def test_model_without_predict_method_is_rejected():
    bundle, external = valid_bundle_parts()
    bundle["model"] = object()

    with pytest.raises(ValueError, match="predict"):
        _validate_bundle(
            "synthetic_india",
            bundle,
            external,
            Path("invalid.joblib"),
        )


def test_wrong_dataset_metadata_is_rejected():
    bundle, external = valid_bundle_parts()
    bundle["metadata"]["dataset"] = "real_olist"

    with pytest.raises(ValueError, match="dataset metadata mismatch"):
        _validate_bundle(
            "synthetic_india",
            bundle,
            external,
            Path("invalid.joblib"),
        )


def test_wrong_model_version_is_rejected():
    bundle, external = valid_bundle_parts()
    bundle["metadata"]["model_version"] = "2.0.0"

    with pytest.raises(ValueError, match="model version"):
        _validate_bundle(
            "synthetic_india",
            bundle,
            external,
            Path("invalid.joblib"),
        )


def test_wrong_prediction_target_is_rejected():
    bundle, external = valid_bundle_parts()
    bundle["metadata"]["prediction_target"] = "wrong_target"

    with pytest.raises(ValueError, match="prediction target"):
        _validate_bundle(
            "synthetic_india",
            bundle,
            external,
            Path("invalid.joblib"),
        )


def test_wrong_feature_order_is_rejected():
    bundle, external = valid_bundle_parts()
    bundle["metadata"]["feature_names"].reverse()

    with pytest.raises(ValueError, match="feature order"):
        _validate_bundle(
            "synthetic_india",
            bundle,
            external,
            Path("invalid.joblib"),
        )


@pytest.mark.parametrize("quantile", [0, -1, float("inf"), float("nan")])
def test_invalid_conformal_quantile_is_rejected(quantile):
    bundle, external = valid_bundle_parts()
    bundle["metadata"]["conformal_quantile_hours"] = quantile
    external["conformal_quantile_hours"] = quantile

    with pytest.raises(ValueError, match="quantile"):
        _validate_bundle(
            "synthetic_india",
            bundle,
            external,
            Path("invalid.joblib"),
        )


def test_external_quantile_mismatch_is_rejected():
    bundle, external = valid_bundle_parts()
    external["conformal_quantile_hours"] += 1

    with pytest.raises(ValueError, match="quantile metadata mismatch"):
        _validate_bundle(
            "synthetic_india",
            bundle,
            external,
            Path("invalid.joblib"),
        )


def test_wrong_target_coverage_is_rejected():
    bundle, external = valid_bundle_parts()
    bundle["metadata"]["target_coverage"] = 0.95

    with pytest.raises(ValueError, match="target coverage"):
        _validate_bundle(
            "synthetic_india",
            bundle,
            external,
            Path("invalid.joblib"),
        )
