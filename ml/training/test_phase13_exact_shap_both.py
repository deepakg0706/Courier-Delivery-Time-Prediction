from pathlib import Path
import time
import numpy as np
import pandas as pd
import shap
import joblib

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
    "real_olist": {
        "validation": ROOT / "ml/training/splits/real_olist/validation.csv",
        "model": (
            ROOT / "ml/artifacts/phase10_selected/real_olist/"
            "hist_gradient_boosting_log_target.joblib"
        ),
    },
    "synthetic_india": {
        "validation": ROOT / "ml/training/splits/synthetic_india/validation.csv",
        "model": (
            ROOT / "ml/artifacts/phase10_selected/synthetic_india/"
            "hist_gradient_boosting.joblib"
        ),
    },
}

print("=" * 90)
print("PHASE 13 EXACT SHAP VALIDATION — BOTH DATASETS")
print("=" * 90)
print("SHAP version:", shap.__version__)
print("Features:", len(FEATURES))
print("Explanation sample: 120 rows")
print("Background sample: 40 rows")
print("No test partitions will be accessed.")

for name, paths in DATASETS.items():
    print("\n" + "=" * 90)
    print("DATASET:", name.upper())
    print("=" * 90)

    validation = pd.read_csv(paths["validation"])

    X = (
        validation[FEATURES]
        .apply(pd.to_numeric, errors="raise")
        .astype("float64")
    )

    assert list(X.columns) == FEATURES
    assert np.isfinite(X.to_numpy()).all() or X.isna().any().any()

    shap_frame = (
        X.sample(n=min(120, len(X)), random_state=43)
        .sort_index()
        .copy()
    )

    background = (
        X.sample(n=min(40, len(X)), random_state=44)
        .sort_index()
        .copy()
    )

    model = joblib.load(paths["model"])

    def predict_hours(data):
        if isinstance(data, pd.DataFrame):
            frame = data.loc[:, FEATURES]
        else:
            frame = pd.DataFrame(data, columns=FEATURES)

        return np.asarray(model.predict(frame), dtype=float)

    background_array = background.to_numpy(dtype=np.float64)
    shap_array = shap_frame.to_numpy(dtype=np.float64)

    direct = predict_hours(shap_frame)
    expected_baseline = float(predict_hours(background).mean())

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

    print("Validation rows:", len(validation))
    print("Explanation rows:", len(shap_frame))
    print("Background rows:", len(background))
    print("Manual baseline:", expected_baseline)
    print("Generating exact SHAP explanations...")

    started = time.perf_counter()
    explanation = explainer(shap_array)
    elapsed = time.perf_counter() - started

    values = np.asarray(explanation.values, dtype=float)
    base = np.asarray(explanation.base_values, dtype=float).reshape(-1)

    assert values.shape == (len(shap_frame), len(FEATURES))
    assert base.shape == (len(shap_frame),)
    assert np.isfinite(values).all()
    assert np.isfinite(base).all()

    reconstructed = base + values.sum(axis=1)
    errors = np.abs(reconstructed - direct)

    maximum_error = float(errors.max())
    mean_error = float(errors.mean())
    baseline_error = float(np.max(np.abs(base - expected_baseline)))

    print("\nRESULTS")
    print("Elapsed seconds:", round(elapsed, 3))
    print("SHAP values shape:", values.shape)
    print("Maximum baseline difference:", baseline_error)
    print("Maximum reconstruction error:", maximum_error)
    print("Mean reconstruction error:", mean_error)
    print("Rows above 1e-8 hours:", int((errors > 1e-8).sum()))
    print("Rows above 1e-6 hours:", int((errors > 1e-6).sum()))

    print("\nGLOBAL FEATURE IMPORTANCE")
    importance = pd.DataFrame({
        "feature": FEATURES,
        "mean_absolute_shap_hours": np.abs(values).mean(axis=0),
        "mean_signed_shap_hours": values.mean(axis=0),
    }).sort_values(
        "mean_absolute_shap_hours",
        ascending=False,
    )

    print(importance.to_string(
        index=False,
        float_format=lambda value: f"{value:.8f}",
    ))

    assert baseline_error < 1e-8, (
        f"{name}: baseline mismatch"
    )

    assert maximum_error < 1e-6, (
        f"{name}: exact SHAP reconstruction failed"
    )

    print("\n", name, "EXACT SHAP VALIDATION: PASSED")

print("\n" + "=" * 90)
print("BOTH DATASET EXACT SHAP VALIDATIONS PASSED")
print("No model artifacts modified.")
print("No dataset files modified.")
print("No test partition accessed.")
print("=" * 90)
