from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
RESULTS = ROOT / "ml/training/results/phase13"
RESULTS.mkdir(parents=True, exist_ok=True)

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

CONFIG = {
    "random_seed": 42,
    "permutation_sample_max": 3000,
    "permutation_repeats": 5,
    "shap_sample_max": 120,
    "shap_background_max": 40,
    "shap_reconstruction_tolerance": 1e-6,
}

DATASETS = {
    "real_olist": {
        "validation": ROOT / "ml/training/splits/real_olist/validation.csv",
        "model": ROOT / "ml/artifacts/phase10_selected/real_olist/hist_gradient_boosting_log_target.joblib",
        "expected_rows": 14466,
    },
    "synthetic_india": {
        "validation": ROOT / "ml/training/splits/synthetic_india/validation.csv",
        "model": ROOT / "ml/artifacts/phase10_selected/synthetic_india/hist_gradient_boosting.joblib",
        "expected_rows": 7500,
    },
}

def deterministic_sample(frame, maximum, seed):
    count = min(maximum, len(frame))
    return frame.sample(n=count, random_state=seed).sort_index().copy()

def analyze_dataset(name, paths):
    print("\n" + "=" * 90)
    print("DATASET:", name.upper())
    print("=" * 90)

    start = time.time()

    validation_path = paths["validation"]
    model_path = paths["model"]

    if not validation_path.is_file():
        raise FileNotFoundError(validation_path)

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    # Only the original validation partition is loaded.
    validation = pd.read_csv(validation_path)

    assert len(validation) == paths["expected_rows"], (
        f"{name}: unexpected validation row count {len(validation)}"
    )

    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in validation.columns]
    assert not missing, f"{name}: missing columns: {missing}"

    # SHAP requires a numeric background array; preserve missing values as float NaN.
    X = validation[FEATURES].apply(pd.to_numeric, errors="raise").astype("float64")
    y = validation[TARGET].astype(float).copy()

    assert list(X.columns) == FEATURES
    assert len(X) == len(y)
    assert np.isfinite(y.to_numpy()).all()
    assert not X.select_dtypes(include="object").shape[1], (
        f"{name}: unexpected non-numeric feature columns"
    )

    model = joblib.load(model_path)

    # Verify the saved model's exact feature order.
    pipeline = model.regressor_ if hasattr(model, "regressor_") else model
    imputer = pipeline.named_steps["imputer"]

    stored_features = list(imputer.feature_names_in_)
    assert stored_features == FEATURES, (
        f"{name}: saved model feature order does not match"
    )

    print("Validation rows:", len(validation))
    print("Feature count:", len(FEATURES))
    print("Model:", type(model).__name__)
    print("Feature order: VERIFIED")

    # -----------------------------------------------------
    # 1. Permutation importance
    # -----------------------------------------------------

    permutation_frame = deterministic_sample(
        X,
        CONFIG["permutation_sample_max"],
        CONFIG["random_seed"],
    )
    permutation_target = y.loc[permutation_frame.index]

    baseline_predictions = model.predict(permutation_frame)
    baseline_mae = mean_absolute_error(
        permutation_target,
        baseline_predictions,
    )

    permutation_result = permutation_importance(
        estimator=model,
        X=permutation_frame,
        y=permutation_target,
        scoring="neg_mean_absolute_error",
        n_repeats=CONFIG["permutation_repeats"],
        random_state=CONFIG["random_seed"],
        n_jobs=1,
    )

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean_mae_increase_hours": permutation_result.importances_mean,
        "importance_std": permutation_result.importances_std,
    })

    importance = importance.sort_values(
        "importance_mean_mae_increase_hours",
        ascending=False,
    ).reset_index(drop=True)

    importance.insert(0, "rank", np.arange(1, len(importance) + 1))

    importance_path = RESULTS / f"{name}_permutation_importance.csv"
    importance.to_csv(importance_path, index=False)

    print("\nPERMUTATION IMPORTANCE")
    print("Baseline MAE:", round(baseline_mae, 4))
    print(importance.to_string(index=False))

    # -----------------------------------------------------
    # 2. SHAP permutation explanations
    # -----------------------------------------------------

    shap_frame = deterministic_sample(
        X,
        CONFIG["shap_sample_max"],
        CONFIG["random_seed"] + 1,
    )

    background = deterministic_sample(
        X,
        CONFIG["shap_background_max"],
        CONFIG["random_seed"] + 2,
    )

    print("\nGenerating SHAP explanations...")
    print("Explanation rows:", len(shap_frame))
    print("Background rows:", len(background))
    print("SHAP algorithm: Exact")
    print(
        "Maximum reconstruction tolerance:",
        CONFIG["shap_reconstruction_tolerance"],
        "hours",
    )

    # Explain the complete pipeline in original delivery-hour units.
    def predict_hours(data):
        if isinstance(data, pd.DataFrame):
            frame = data.loc[:, FEATURES]
        else:
            frame = pd.DataFrame(data, columns=FEATURES)

        predictions = np.asarray(model.predict(frame), dtype=float)
        return predictions

    # Use a homogeneous float64 NumPy array to avoid pandas object-dtype issues.
    background_array = background.to_numpy(dtype=np.float64)
    shap_array = shap_frame.to_numpy(dtype=np.float64)

    masker = shap.maskers.Independent(
        background_array,
        max_samples=len(background_array),
    )

    explainer = shap.Explainer(
        predict_hours,
        masker,
        algorithm="exact",
        feature_names=FEATURES,
    )

    shap_values = explainer(shap_array)

    values = np.asarray(shap_values.values)

    assert values.shape == (len(shap_frame), len(FEATURES)), (
        f"{name}: unexpected SHAP array shape {values.shape}"
    )
    assert np.isfinite(values).all()

    global_shap = pd.DataFrame({
        "feature": FEATURES,
        "mean_absolute_shap_hours": np.abs(values).mean(axis=0),
        "mean_signed_shap_hours": values.mean(axis=0),
    })

    global_shap = global_shap.sort_values(
        "mean_absolute_shap_hours",
        ascending=False,
    ).reset_index(drop=True)

    global_shap.insert(0, "rank", np.arange(1, len(global_shap) + 1))

    shap_global_path = RESULTS / f"{name}_shap_global_importance.csv"
    global_shap.to_csv(shap_global_path, index=False)

    # Save individual explanation values with corresponding features.
    shap_rows = pd.DataFrame(
        values,
        columns=[f"shap_{feature}" for feature in FEATURES],
    )

    feature_rows = shap_frame.reset_index(drop=True)
    shap_rows = pd.concat(
        [feature_rows, shap_rows.reset_index(drop=True)],
        axis=1,
    )

    shap_rows.insert(0, "validation_row_index", shap_frame.index.to_numpy())

    base_values = np.asarray(
        shap_values.base_values,
        dtype=float,
    ).reshape(-1)

    assert len(base_values) == len(shap_frame)
    assert np.isfinite(base_values).all()

    shap_rows["base_value"] = base_values

    shap_rows["actual_delivery_hours"] = y.loc[
        shap_frame.index
    ].to_numpy()

    shap_rows["predicted_delivery_hours"] = predict_hours(
        shap_frame
    )

    shap_values_path = RESULTS / f"{name}_shap_sample_values.csv"
    shap_rows.to_csv(shap_values_path, index=False)

    # -----------------------------------------------------
    # 3. SHAP beeswarm visualization
    # -----------------------------------------------------

    plt.figure()
    shap.plots.beeswarm(
        shap_values,
        max_display=len(FEATURES),
        show=False,
    )

    plt.title(f"{name.replace('_', ' ').title()} - SHAP Summary")
    plt.tight_layout()

    plot_path = RESULTS / f"{name}_shap_summary.png"
    plt.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close("all")

    # -----------------------------------------------------
    # 4. Prediction and SHAP consistency
    # -----------------------------------------------------

    shap_prediction = (
        np.asarray(shap_values.base_values).reshape(-1)
        + values.sum(axis=1)
    )

    direct_prediction = predict_hours(shap_frame)

    reconstruction_error = np.abs(
        shap_prediction - direct_prediction
    )

    max_reconstruction_error = float(reconstruction_error.max())

    # Exact SHAP must reconstruct the model output within
    # a strict absolute numerical tolerance.
    assert np.allclose(
        shap_prediction,
        direct_prediction,
        rtol=0.0,
        atol=CONFIG["shap_reconstruction_tolerance"],
    ), (
        f"{name}: SHAP additive reconstruction failed; "
        f"maximum error={max_reconstruction_error}"
    )

    print("\nSHAP GLOBAL IMPORTANCE")
    print(global_shap.to_string(index=False))

    print("\nSHAP additive reconstruction: PASSED")
    print("Maximum reconstruction error:", max_reconstruction_error)

    elapsed = time.time() - start

    return {
        "dataset": name,
        "status": "passed",
        "validation_rows": len(validation),
        "feature_count": len(FEATURES),
        "permutation_sample_rows": len(permutation_frame),
        "permutation_repeats": CONFIG["permutation_repeats"],
        "baseline_validation_sample_mae_hours": float(baseline_mae),
        "shap_explanation_rows": len(shap_frame),
        "shap_background_rows": len(background),
        "shap_algorithm": "exact",
        "shap_reconstruction_tolerance_hours": CONFIG[
            "shap_reconstruction_tolerance"
        ],
        "shap_max_additive_reconstruction_error_hours": max_reconstruction_error,
        "test_partition_accessed": False,
        "model_modified": False,
        "outputs": {
            "permutation_importance": str(importance_path.relative_to(ROOT)),
            "shap_global_importance": str(shap_global_path.relative_to(ROOT)),
            "shap_sample_values": str(shap_values_path.relative_to(ROOT)),
            "shap_summary_plot": str(plot_path.relative_to(ROOT)),
        },
        "elapsed_seconds": round(elapsed, 2),
    }

print("=" * 90)
print("PHASE 13 - PERMUTATION IMPORTANCE AND SHAP")
print("=" * 90)

results = []

for dataset_name, dataset_paths in DATASETS.items():
    results.append(analyze_dataset(dataset_name, dataset_paths))

manifest = {
    "phase": 13,
    "step": "validation_permutation_importance_and_shap",
    "status": "passed",
    "method": {
        "permutation_importance": "sklearn_permutation_importance",
        "shap": "shap_exact_explainer",
        "prediction_units": "hours",
    },
    "features": FEATURES,
    "target": TARGET,
    "configuration": CONFIG,
    "independent_test_data_accessed": False,
    "models_retrained": False,
    "selected_model_artifacts_modified": False,
    "datasets": results,
}

manifest_path = RESULTS / "phase13_explainability_manifest.json"

manifest_path.write_text(
    json.dumps(manifest, indent=4),
    encoding="utf-8",
)

saved_manifest = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

assert saved_manifest["status"] == "passed"
assert len(saved_manifest["datasets"]) == 2
assert all(item["status"] == "passed" for item in saved_manifest["datasets"])

print("\n" + "=" * 90)
print("PHASE 13 STEP 2B COMPLETED SUCCESSFULLY")
print("=" * 90)
print("Datasets analyzed:", len(results))
print("Feature count:", len(FEATURES))
print("Permutation importance: PASSED")
print("SHAP explanations: PASSED")
print("SHAP reconstruction: PASSED")
print("Independent test data accessed: NO")
print("Selected models modified: NO")
print("Manifest:", manifest_path)
