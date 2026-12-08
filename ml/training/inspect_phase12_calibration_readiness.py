from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
RESULTS = ROOT / "ml" / "training" / "results"
PHASE10 = RESULTS / "phase10"

FILES = {
    "real_olist": (
        PHASE10 / "real_olist_log_target_validation_residuals.csv",
        "hist_gradient_boosting",
    ),
    "synthetic_india": (
        PHASE10 / "validation_residuals.csv",
        "hist_gradient_boosting",
    ),
}

manifest_path = (
    PHASE10 / "phase10_model_selection_manifest.json"
)

print("=" * 85)
print("PHASE 12 - CALIBRATION DATA READINESS INSPECTION")
print("=" * 85)

if not manifest_path.exists():
    raise FileNotFoundError(manifest_path)

manifest = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

print("\nMODEL SELECTION MANIFEST")
print("Path:", manifest_path)
print(json.dumps(manifest, indent=2)[:5000])

summary = {}

for dataset, (path, selected_model) in FILES.items():
    print("\n" + "=" * 85)
    print("DATASET:", dataset.upper())
    print("=" * 85)

    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    print("File:", path)
    print("Rows:", len(frame))
    print("Columns:", list(frame.columns))
    print("\nColumn types:")
    print(frame.dtypes.to_string())

    if len(frame) == 0:
        raise AssertionError(f"{dataset}: residual file is empty")

    model_column = next(
        (
            c for c in frame.columns
            if c.lower() in {"model", "model_name", "estimator"}
        ),
        None,
    )

    dataset_column = next(
        (
            c for c in frame.columns
            if c.lower() in {"dataset", "dataset_name", "dataset_source"}
        ),
        None,
    )

    print("\nModel column:", model_column)
    if model_column:
        print("Available models:")
        print(frame[model_column].value_counts(dropna=False).to_string())

    print("Dataset column:", dataset_column)
    if dataset_column:
        print("Available dataset labels:")
        print(frame[dataset_column].value_counts(dropna=False).to_string())

    selected = frame.copy()

    if model_column:
        selected = selected[
            selected[model_column].astype(str).str.lower()
            == selected_model.lower()
        ]

    if dataset_column:
        matching = selected[
            selected[dataset_column].astype(str).str.lower()
            .str.contains(dataset.replace("_", "|"), regex=True)
        ]
        if len(matching):
            selected = matching

    print("\nSelected-model residual rows:", len(selected))

    if len(selected) == 0:
        raise AssertionError(
            f"{dataset}: selected model residuals not found. "
            "Inspect the model labels above."
        )

    # Identify an existing absolute-error column.
    absolute_column = next(
        (
            c for c in selected.columns
            if c.lower() in {
                "absolute_error_hours",
                "abs_error_hours",
                "absolute_error",
                "abs_error",
            }
        ),
        None,
    )

    signed_column = next(
        (
            c for c in selected.columns
            if c.lower() in {
                "signed_error_hours",
                "residual_hours",
                "residual",
                "error_hours",
                "signed_error",
            }
        ),
        None,
    )

    timestamp_column = next(
        (
            c for c in selected.columns
            if any(word in c.lower() for word in [
                "timestamp", "datetime", "date"
            ])
        ),
        None,
    )

    actual_column = next(
        (
            c for c in selected.columns
            if c.lower() in {
                "actual_hours",
                "actual_delivery_hours",
                "actual",
                "y_true",
            }
        ),
        None,
    )

    predicted_column = next(
        (
            c for c in selected.columns
            if c.lower() in {
                "predicted_hours",
                "prediction_hours",
                "predicted",
                "y_pred",
            }
        ),
        None,
    )

    print("\nDetected fields:")
    print("Absolute error:", absolute_column)
    print("Signed error:", signed_column)
    print("Timestamp:", timestamp_column)
    print("Actual:", actual_column)
    print("Predicted:", predicted_column)

    if absolute_column:
        errors = pd.to_numeric(
            selected[absolute_column], errors="coerce"
        )
    elif signed_column:
        errors = pd.to_numeric(
            selected[signed_column], errors="coerce"
        ).abs()
    elif actual_column and predicted_column:
        errors = (
            pd.to_numeric(selected[predicted_column], errors="coerce")
            - pd.to_numeric(selected[actual_column], errors="coerce")
        ).abs()
    else:
        raise AssertionError(
            f"{dataset}: unable to identify residual/error columns"
        )

    errors = errors.dropna()

    if len(errors) == 0 or not np.isfinite(errors).all():
        raise AssertionError(
            f"{dataset}: residual errors are empty or non-finite"
        )

    print("\nABSOLUTE VALIDATION ERROR DISTRIBUTION (HOURS)")
    print(errors.describe(
        percentiles=[0.50, 0.80, 0.90, 0.95, 0.99]
    ).to_string())

    monthly_summary = None

    if timestamp_column:
        timestamps = pd.to_datetime(
            selected[timestamp_column],
            errors="coerce",
        )

        valid = timestamps.notna()

        if valid.any():
            monthly = pd.DataFrame({
                "month": timestamps[valid].dt.to_period("M").astype(str),
                "absolute_error": errors.reindex(
                    selected.index
                )[valid],
            }).dropna()

            monthly_summary = (
                monthly.groupby("month")["absolute_error"]
                .agg(["count", "median", "mean", "quantile"])
            )

            print("\nMONTHLY ABSOLUTE ERROR SUMMARY")
            print(
                monthly.groupby("month")["absolute_error"]
                .agg(
                    records="count",
                    median="median",
                    mean="mean",
                    p90=lambda x: x.quantile(0.90),
                )
                .to_string()
            )

    summary[dataset] = {
        "file": str(path.relative_to(ROOT)),
        "selected_model": selected_model,
        "selected_rows": int(len(selected)),
        "valid_absolute_errors": int(len(errors)),
        "absolute_error_quantiles_hours": {
            "median": float(errors.quantile(0.50)),
            "p80": float(errors.quantile(0.80)),
            "p90": float(errors.quantile(0.90)),
            "p95": float(errors.quantile(0.95)),
            "p99": float(errors.quantile(0.99)),
        },
        "timestamp_column": timestamp_column,
        "actual_column": actual_column,
        "predicted_column": predicted_column,
        "absolute_error_column": absolute_column,
        "signed_error_column": signed_column,
    }

output = (
    ROOT / "ml" / "training" / "results"
    / "phase12_calibration_readiness.json"
)

output.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8",
)

print("\n" + "=" * 85)
print("PHASE 12 READINESS INSPECTION COMPLETED")
print("=" * 85)
print("Datasets inspected:", len(summary))
print("Validation residual rows:")
for dataset, item in summary.items():
    print(
        f"  {dataset}: {item['selected_rows']:,} "
        f"(valid errors: {item['valid_absolute_errors']:,})"
    )
print("Readiness summary:", output)
print("Independent test predictions accessed: NO")
print("Models retrained: NO")
print("Calibration performed: NO")
