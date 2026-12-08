from pathlib import Path

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
SCRIPT = ROOT / "ml/training/analyze_phase13_explainability.py"

code = SCRIPT.read_text(encoding="utf-8")

replacements = [
    (
        '    X = validation[FEATURES].copy()\n',
        '    # SHAP requires a numeric background array; preserve missing values as float NaN.\n'
        '    X = validation[FEATURES].apply(pd.to_numeric, errors="raise").astype("float64")\n'
    ),
    (
        '    masker = shap.maskers.Independent(\n'
        '        background,\n'
        '        max_samples=len(background),\n'
        '    )\n',
        '    # Use a homogeneous float64 NumPy array to avoid pandas object-dtype issues.\n'
        '    background_array = background.to_numpy(dtype=np.float64)\n'
        '    shap_array = shap_frame.to_numpy(dtype=np.float64)\n'
        '\n'
        '    masker = shap.maskers.Independent(\n'
        '        background_array,\n'
        '        max_samples=len(background_array),\n'
        '    )\n'
    ),
    (
        '    shap_values = explainer(\n'
        '        shap_frame,\n'
        '        max_evals=CONFIG["shap_max_evals"],\n'
        '        silent=True,\n'
        '    )\n',
        '    shap_values = explainer(\n'
        '        shap_array,\n'
        '        max_evals=CONFIG["shap_max_evals"],\n'
        '        silent=True,\n'
        '    )\n'
    ),
]

for old, new in replacements:
    count = code.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one matching code section, found {count}. "
            "No further changes were made."
        )
    code = code.replace(old, new, 1)

SCRIPT.write_text(code, encoding="utf-8")

verified = SCRIPT.read_text(encoding="utf-8")
assert 'astype("float64")' in verified
assert 'background.to_numpy(dtype=np.float64)' in verified
assert 'shap_frame.to_numpy(dtype=np.float64)' in verified

print("PHASE 13 SHAP INPUT PATCH: PASSED")
print("Validation features: float64")
print("SHAP background: float64 NumPy array")
print("SHAP explanation input: float64 NumPy array")
print("Missing values: preserved as NaN")
print("Model artifacts modified: NO")
