from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
RESULTS = ROOT / "ml/training/results/phase13"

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

manifest_path = RESULTS / "phase13_explainability_manifest.json"
assert manifest_path.is_file(), "Manifest missing"

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

assert manifest["status"] == "passed"
assert manifest["method"]["shap"] == "shap_exact_explainer"
assert manifest["independent_test_data_accessed"] is False
assert manifest["models_retrained"] is False
assert manifest["selected_model_artifacts_modified"] is False
assert len(manifest["datasets"]) == 2

print("=" * 85)
print("PHASE 13 EXACT SHAP - SAVED ARTIFACT VERIFICATION")
print("=" * 85)

for item in manifest["datasets"]:
    name = item["dataset"]

    print(f"\nDATASET: {name.upper()}")

    assert item["status"] == "passed"
    assert item["shap_algorithm"] == "exact"
    assert item["shap_explanation_rows"] == 120
    assert item["shap_background_rows"] == 40
    assert item["test_partition_accessed"] is False
    assert item["model_modified"] is False

    outputs = item["outputs"]

    sample_path = ROOT / outputs["shap_sample_values"]
    global_path = ROOT / outputs["shap_global_importance"]
    permutation_path = ROOT / outputs["permutation_importance"]
    plot_path = ROOT / outputs["shap_summary_plot"]

    for file_path in [
        sample_path,
        global_path,
        permutation_path,
        plot_path,
    ]:
        assert file_path.is_file(), f"Missing output: {file_path}"
        print("Output exists:", file_path.name)

    sample = pd.read_csv(sample_path)
    global_importance = pd.read_csv(global_path)
    permutation = pd.read_csv(permutation_path)

    shap_columns = [f"shap_{feature}" for feature in FEATURES]

    required_columns = (
        FEATURES
        + shap_columns
        + [
            "validation_row_index",
            "base_value",
            "actual_delivery_hours",
            "predicted_delivery_hours",
        ]
    )

    missing = [
        column for column in required_columns
        if column not in sample.columns
    ]

    assert not missing, f"Missing SHAP sample columns: {missing}"
    assert len(sample) == 120
    assert len(global_importance) == 10
    assert len(permutation) == 10

    shap_matrix = sample[shap_columns].to_numpy(dtype=float)
    base_values = sample["base_value"].to_numpy(dtype=float)
    predictions = sample["predicted_delivery_hours"].to_numpy(dtype=float)

    reconstructed = base_values + shap_matrix.sum(axis=1)
    errors = np.abs(reconstructed - predictions)

    assert np.isfinite(shap_matrix).all()
    assert np.isfinite(base_values).all()
    assert np.isfinite(predictions).all()
    assert np.isfinite(errors).all()

    max_error = float(errors.max())

    assert max_error <= 1e-6, (
        f"{name}: saved CSV reconstruction failed: {max_error}"
    )

    assert global_importance["feature"].nunique() == 10
    assert permutation["feature"].nunique() == 10

    print("SHAP sample rows:", len(sample))
    print("Base values saved: YES")
    print("Global SHAP features:", len(global_importance))
    print("Permutation features:", len(permutation))
    print("Saved CSV reconstruction maximum error:", max_error)
    print("Artifact verification: PASSED")

print("\n" + "=" * 85)
print("PHASE 13 STEP 2B FINAL ARTIFACT VERIFICATION: PASSED")
print("Both datasets: PASSED")
print("Manifest: PASSED")
print("CSV files: PASSED")
print("SHAP plots: PASSED")
print("Independent test data accessed: NO")
print("Selected model artifacts modified: NO")
print("=" * 85)
