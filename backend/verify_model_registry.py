from app.services.model_registry import (
    EXPECTED_FEATURES,
    load_all_models,
)

print("\n==============================================")
print("PHASE 15.3 — MODEL REGISTRY VERIFICATION")
print("==============================================")

models = load_all_models()

for dataset, loaded in models.items():
    print(f"\nDataset: {dataset}")
    print("Model version:", loaded.metadata["model_version"])
    print("Algorithm:", loaded.metadata["algorithm"])
    print("Feature count:", len(loaded.metadata["feature_names"]))
    print("Feature order:", "PASS")
    print(
        "Conformal quantile:",
        f"{loaded.conformal_quantile_hours:.10f} hours"
    )
    print("Prediction method:", callable(loaded.model.predict))
    print("Bundle exists:", loaded.bundle_path.is_file())

    assert loaded.metadata["feature_names"] == EXPECTED_FEATURES
    assert callable(loaded.model.predict)
    assert loaded.conformal_quantile_hours > 0
    assert loaded.bundle_path.is_file()

print("\nBoth model bundles loaded and validated.")
print("PHASE 15.3 MODEL REGISTRY VERIFICATION: PASSED")
