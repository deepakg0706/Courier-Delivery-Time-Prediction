from pathlib import Path

path = Path(
    r"C:\Projects\Courier-Delivery-Time-Prediction"
    r"\ml\training\analyze_phase13_explainability.py"
)

source = path.read_text(encoding="utf-8")
updated = source

replacements = [
    (
        '''    "shap_background_max": 40,
    "shap_max_evals": 2 * len(FEATURES) + 1,
''',
        '''    "shap_background_max": 40,
    "shap_reconstruction_tolerance": 1e-6,
'''
    ),
    (
        '''    print("Maximum evaluations per explanation:", CONFIG["shap_max_evals"])
''',
        '''    print("SHAP algorithm: Exact")
    print(
        "Maximum reconstruction tolerance:",
        CONFIG["shap_reconstruction_tolerance"],
        "hours",
    )
'''
    ),
    (
        '''    explainer = shap.Explainer(
        predict_hours,
        masker,
        algorithm="permutation",
        feature_names=FEATURES,
    )

    shap_values = explainer(
        shap_array,
        max_evals=CONFIG["shap_max_evals"],
        silent=True,
    )
''',
        '''    explainer = shap.Explainer(
        predict_hours,
        masker,
        algorithm="exact",
        feature_names=FEATURES,
    )

    shap_values = explainer(shap_array)
'''
    ),
    (
        '''    shap_rows.insert(0, "validation_row_index", shap_frame.index.to_numpy())

    shap_rows["actual_delivery_hours"] = y.loc[
''',
        '''    shap_rows.insert(0, "validation_row_index", shap_frame.index.to_numpy())

    base_values = np.asarray(
        shap_values.base_values,
        dtype=float,
    ).reshape(-1)

    assert len(base_values) == len(shap_frame)
    assert np.isfinite(base_values).all()

    shap_rows["base_value"] = base_values

    shap_rows["actual_delivery_hours"] = y.loc[
'''
    ),
    (
        '''    # Permutation SHAP should reconstruct the model output
    # within a small numerical tolerance.
    assert np.allclose(
        shap_prediction,
        direct_prediction,
        rtol=1e-4,
        atol=1e-3,
    ), (
''',
        '''    # Exact SHAP must reconstruct the model output within
    # a strict absolute numerical tolerance.
    assert np.allclose(
        shap_prediction,
        direct_prediction,
        rtol=0.0,
        atol=CONFIG["shap_reconstruction_tolerance"],
    ), (
'''
    ),
    (
        '''        "shap_max_evaluations": CONFIG["shap_max_evals"],
        "shap_max_additive_reconstruction_error_hours": max_reconstruction_error,
''',
        '''        "shap_algorithm": "exact",
        "shap_reconstruction_tolerance_hours": CONFIG[
            "shap_reconstruction_tolerance"
        ],
        "shap_max_additive_reconstruction_error_hours": max_reconstruction_error,
'''
    ),
    (
        '''        "shap": "shap_permutation_explainer",
''',
        '''        "shap": "shap_exact_explainer",
'''
    ),
]

for index, (old, new) in enumerate(replacements, start=1):
    count = updated.count(old)

    if count != 1:
        raise RuntimeError(
            f"Patch {index} expected exactly one match; found {count}. "
            "Original script has not been changed."
        )

    updated = updated.replace(old, new, 1)
    print(f"Patch {index}/{len(replacements)}: PASSED")

# Confirm no obsolete Permutation SHAP configuration remains.
for forbidden in [
    'CONFIG["shap_max_evals"]',
    'algorithm="permutation"',
    '"shap": "shap_permutation_explainer"',
    '"shap_max_evaluations"',
]:
    if forbidden in updated:
        raise RuntimeError(
            f"Obsolete SHAP configuration remains: {forbidden}"
        )

# Confirm required Exact SHAP implementation is present.
required = [
    'algorithm="exact"',
    'shap_values = explainer(shap_array)',
    'shap_rows["base_value"] = base_values',
    'rtol=0.0',
    'atol=CONFIG["shap_reconstruction_tolerance"]',
    '"shap": "shap_exact_explainer"',
]

for item in required:
    if item not in updated:
        raise RuntimeError(f"Required Exact SHAP code missing: {item}")

# Write only after all checks pass.
path.write_text(updated, encoding="utf-8")

# Read-back verification.
saved = path.read_text(encoding="utf-8")

assert saved == updated
assert 'algorithm="exact"' in saved
assert 'algorithm="permutation"' not in saved
assert 'shap_rows["base_value"] = base_values' in saved

print("\nMAIN SCRIPT UPDATED SUCCESSFULLY")
print("Exact SHAP: configured")
print("Base values: saved per explanation")
print("Reconstruction tolerance: 1e-6 hours")
print("Obsolete permutation SHAP configuration: absent")
print("Selected model artifacts modified: NO")
print("Dataset files modified: NO")
