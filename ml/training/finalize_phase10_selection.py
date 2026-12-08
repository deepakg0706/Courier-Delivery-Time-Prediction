from pathlib import Path
import json
import shutil

import joblib
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

ARTIFACT_ROOT = ROOT / "ml" / "artifacts"
RESULT_DIR = ROOT / "ml" / "training" / "results" / "phase10"
SPLIT_ROOT = ROOT / "ml" / "training" / "splits"

SELECTED_ROOT = ARTIFACT_ROOT / "phase10_selected"

SELECTIONS = {
    "real_olist": {
        "model": "hist_gradient_boosting",
        "transformation": "log1p",
        "source": (
            ARTIFACT_ROOT
            / "phase10_log_target"
            / "real_olist"
            / "hist_gradient_boosting_log_target.joblib"
        ),
        "destination": (
            SELECTED_ROOT
            / "real_olist"
            / "hist_gradient_boosting_log_target.joblib"
        ),
        "reason": (
            "Best validation MAE among the compared HGB candidates; "
            "lower median absolute error, P90 absolute error and bias "
            "than the original-target HGB model. RMSE also improved "
            "slightly. Extreme long-duration errors remain a limitation."
        ),
        "validation_metrics": {
            "mae_hours": 95.384958,
            "rmse_hours": 150.994701,
            "median_absolute_error_hours": 64.565896,
            "r2": 0.210350,
            "p90_absolute_error_hours": 192.335,
            "mean_signed_error_hours": 16.508,
        },
    },
    "synthetic_india": {
        "model": "hist_gradient_boosting",
        "transformation": "none",
        "source": (
            ARTIFACT_ROOT
            / "phase9_candidates"
            / "synthetic_india"
            / "hist_gradient_boosting.joblib"
        ),
        "destination": (
            SELECTED_ROOT
            / "synthetic_india"
            / "hist_gradient_boosting.joblib"
        ),
        "reason": (
            "Original-target HGB has lower validation RMSE and "
            "substantially lower absolute mean bias than log-target HGB. "
            "The log-target model has only a marginal MAE advantage."
        ),
        "validation_metrics": {
            "mae_hours": 17.4764,
            "rmse_hours": 24.8243,
            "median_absolute_error_hours": 10.7069,
            "r2": 0.47238,
            "p90_absolute_error_hours": 40.0312,
            "mean_signed_error_hours": -0.6764,
        },
    },
}

# Ensure the selected source artifacts exist.
for dataset, selection in SELECTIONS.items():
    source = selection["source"]

    if not source.exists():
        raise FileNotFoundError(
            f"Selected model artifact missing: {source}"
        )

    selection["destination"].parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(source, selection["destination"])

    if selection["destination"].stat().st_size == 0:
        raise RuntimeError(
            f"Copied artifact is empty: {selection['destination']}"
        )

    print(
        f"{dataset}: selected artifact copied successfully"
    )

# Verify model loading and validation-only prediction.
for dataset, selection in SELECTIONS.items():
    model = joblib.load(selection["destination"])

    validation_path = (
        SPLIT_ROOT / dataset / "validation.csv"
    )

    validation = pd.read_csv(validation_path)

    features = [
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

    sample = validation[features].head(10)
    predictions = np.asarray(model.predict(sample), dtype=float)

    assert len(predictions) == 10
    assert np.isfinite(predictions).all()

    print(
        f"{dataset}: model load and validation smoke test PASSED"
    )

# Confirm the test files have not been opened or evaluated by this script.
# No test CSV is loaded anywhere in this script.

manifest = {
    "phase": 10,
    "status": "model_selection_completed_pending_test_evaluation",
    "selection_basis": "chronological_validation_only",
    "test_partitions_used": False,
    "prediction_scenario": "at_pickup_or_carrier_handover",
    "selected_models": {},
    "limitations": [
        (
            "Real Olist represents Brazilian carrier-handover-to-customer "
            "delivery, not Indian courier operations."
        ),
        (
            "Synthetic India performance reflects simulated data and "
            "is not empirical evidence of actual Indian courier accuracy."
        ),
        (
            "Real Olist extreme long-duration predictions remain "
            "substantially inaccurate."
        ),
        (
            "The two datasets have different target definitions and "
            "must be evaluated separately."
        ),
    ],
}

for dataset, selection in SELECTIONS.items():
    manifest["selected_models"][dataset] = {
        "model": selection["model"],
        "target_transformation": selection["transformation"],
        "artifact": str(selection["destination"].relative_to(ROOT)),
        "artifact_size_bytes": selection["destination"].stat().st_size,
        "validation_metrics": selection["validation_metrics"],
        "selection_reason": selection["reason"],
    }

manifest_path = RESULT_DIR / "phase10_model_selection_manifest.json"

manifest_path.write_text(
    json.dumps(manifest, indent=4),
    encoding="utf-8",
)

lines = [
    "PHASE 10 - MODEL SELECTION REPORT",
    "=" * 75,
    "",
    "Selection basis: chronological validation partitions only.",
    "Test partitions used: NO.",
    "Prediction scenario: at pickup / carrier handover.",
    "",
]

for dataset, selection in SELECTIONS.items():
    metrics = selection["validation_metrics"]

    lines.extend([
        dataset.upper(),
        "-" * 75,
        f"Selected model: {selection['model']}",
        f"Target transformation: {selection['transformation']}",
        f"Artifact: {selection['destination'].relative_to(ROOT)}",
        f"Artifact size: {selection['destination'].stat().st_size:,} bytes",
        f"Validation MAE: {metrics['mae_hours']:.4f} hours",
        f"Validation RMSE: {metrics['rmse_hours']:.4f} hours",
        (
            "Validation median AE: "
            f"{metrics['median_absolute_error_hours']:.4f} hours"
        ),
        f"Validation R2: {metrics['r2']:.5f}",
        (
            "Validation P90 absolute error: "
            f"{metrics['p90_absolute_error_hours']:.3f} hours"
        ),
        (
            "Validation mean signed error: "
            f"{metrics['mean_signed_error_hours']:.3f} hours"
        ),
        f"Reason: {selection['reason']}",
        "",
    ])

lines.extend([
    "IMPORTANT LIMITATIONS",
    "-" * 75,
    *[f"- {item}" for item in manifest["limitations"]],
    "",
    "NEXT: Phase 11 - Independent chronological test evaluation.",
])

report_path = RESULT_DIR / "phase10_model_selection_report.txt"

report_path.write_text(
    "\n".join(lines),
    encoding="utf-8",
)

# Independent manifest and artifact verification.
loaded_manifest = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

assert loaded_manifest["test_partitions_used"] is False
assert len(loaded_manifest["selected_models"]) == 2

for dataset in SELECTIONS:
    artifact = ROOT / loaded_manifest[
        "selected_models"
    ][dataset]["artifact"]

    assert artifact.exists()
    assert artifact.stat().st_size > 0

print("\n" + "=" * 75)
print("PHASE 10 STEP 7 COMPLETED")
print("=" * 75)
print("Selected model artifacts: 2")
print("Manifest:", manifest_path)
print("Report:", report_path)
print("Model loading: PASSED")
print("Validation smoke predictions: PASSED")
print("Test partitions used: NO")
print("Selection verification: PASSED")
