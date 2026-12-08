from pathlib import Path

path = Path(
    r"C:\Projects\Courier-Delivery-Time-Prediction\ml\features\engineer_features.py"
)

code = path.read_text(encoding="utf-8")

old = '''    if not np.isfinite(
        result[FEATURE_COLUMNS]
        .select_dtypes(include="number")
        .to_numpy(dtype=float)
    ).all():
        raise ValueError("Infinite numeric feature value detected.")
'''

new = '''    numeric_features = result[FEATURE_COLUMNS].select_dtypes(
        include="number"
    )

    # Missing values are intentionally preserved in these columns.
    allowed_missing = {
        "package_weight_kg",
        "package_volume_cm3",
        "purchase_to_carrier_hours",
    }

    unexpected_missing = [
        column
        for column in FEATURE_COLUMNS
        if column not in allowed_missing
        and result[column].isna().any()
    ]

    if unexpected_missing:
        raise ValueError(
            f"Unexpected missing feature values: {unexpected_missing}"
        )

    # NaN is allowed for the three documented columns.
    # Positive and negative infinity are never allowed.
    if np.isinf(numeric_features.to_numpy(dtype=float)).any():
        raise ValueError("Infinite numeric feature value detected.")
'''

if code.count(old) != 1:
    raise RuntimeError(
        "Expected validation block was not found exactly once. "
        "No changes made."
    )

path.write_text(code.replace(old, new), encoding="utf-8")

print("Feature validation patch applied successfully.")
