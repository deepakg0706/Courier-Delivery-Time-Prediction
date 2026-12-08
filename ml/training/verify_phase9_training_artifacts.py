from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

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
    "real_olist": 14466,
    "synthetic_india": 7500,
}

MODELS = [
    "dummy_median",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "xgboost",
]

def verify_dataset(dataset, expected_validation_rows):
    print("\n" + "=" * 75)
    print("VERIFYING:", dataset.upper())
    print("=" * 75)

    artifact_dir = (
        ROOT / "ml" / "artifacts" / "phase9_candidates" / dataset
    )
    result_dir = (
        ROOT / "ml" / "training" / "results" / "phase9" / dataset
    )
    split_dir = ROOT / "ml" / "training" / "splits" / dataset

    validation = pd.read_csv(split_dir / "validation.csv")
    assert len(validation) == expected_validation_rows

    X_sample = validation[FEATURES].head(5)

    metrics_path = result_dir / "validation_model_metrics.csv"
    report_path = result_dir / "training_report.json"

    assert metrics_path.exists()
    assert report_path.exists()

    metrics = pd.read_csv(metrics_path)

    required_metrics = {
        "model",
        "mae_hours",
        "rmse_hours",
        "median_absolute_error_hours",
        "r2",
    }

    assert required_metrics.issubset(metrics.columns)
    assert len(metrics) == 5
    assert metrics["model"].is_unique
    assert set(metrics["model"]) == set(MODELS)

    for column in [
        "mae_hours",
        "rmse_hours",
        "median_absolute_error_hours",
        "r2",
    ]:
        assert np.isfinite(metrics[column]).all()

    print("Validation metrics CSV: PASSED")

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    print("Training report JSON: PASSED")
    print("Report top-level keys:", list(report.keys()))

    for model_name in MODELS:
        model_path = artifact_dir / f"{model_name}.joblib"

        assert model_path.exists(), f"Missing model: {model_path}"
        assert model_path.stat().st_size > 0

        model = joblib.load(model_path)
        predictions = np.asarray(model.predict(X_sample))

        assert predictions.shape == (5,)
        assert np.isfinite(predictions).all()

        print(
            f"{model_name}: LOAD AND PREDICTION PASSED "
            f"({model_path.stat().st_size:,} bytes)"
        )

    print("\nAll five saved candidates verified:", dataset)


def main():
    for dataset, rows in DATASETS.items():
        verify_dataset(dataset, rows)

    combined_path = (
        ROOT
        / "ml"
        / "training"
        / "results"
        / "phase9"
        / "all_datasets_validation_metrics.csv"
    )

    assert combined_path.exists()

    combined = pd.read_csv(combined_path)
    assert len(combined) == 10
    assert combined["model"].notna().all()

    print("\nCombined metrics: 10 candidate rows PASSED")

    print("\n" + "=" * 75)
    print("PHASE 9 TRAINING ARTIFACT VERIFICATION PASSED.")
    print("Validation data used for smoke predictions only.")
    print("Test partitions remain untouched.")
    print("=" * 75)


if __name__ == "__main__":
    main()
