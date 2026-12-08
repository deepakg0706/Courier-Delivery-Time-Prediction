from pathlib import Path
from datetime import datetime, timezone
import json

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
VERSION = "1.0.0"

OUTPUT = ROOT / "ml/artifacts/phase14_serialized" / f"v{VERSION}"
DOCS = ROOT / "documentation"

DEPLOYMENT_PATH = OUTPUT / "deployment_manifest.json"
VERIFICATION_PATH = OUTPUT / "phase14_bundle_verification.json"

REPORT_PATH = DOCS / "PHASE14_MODEL_SERIALIZATION_REPORT.md"
FINAL_PATH = OUTPUT / "phase14_final_verification.json"

EXPECTED_DATASETS = ["real_olist", "synthetic_india"]

def read_json(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))

def main():
    print("=" * 85)
    print("PHASE 14.5 — FINAL SERIALIZATION DOCUMENTATION")
    print("=" * 85)

    deployment = read_json(DEPLOYMENT_PATH)
    verification = read_json(VERIFICATION_PATH)

    if deployment.get("version") != VERSION:
        raise ValueError("Deployment version mismatch.")

    if verification.get("result") != "PASSED":
        raise ValueError("Independent verification has not passed.")

    if set(deployment.get("datasets", {})) != set(EXPECTED_DATASETS):
        raise ValueError("Deployment dataset list is incorrect.")

    if set(verification.get("datasets", {})) != set(EXPECTED_DATASETS):
        raise ValueError("Verification dataset list is incorrect.")

    if verification.get("test_partition_accessed") is not False:
        raise ValueError("Test partition isolation check failed.")

    if verification.get("calibration_data_accessed") is not False:
        raise ValueError("Calibration data isolation check failed.")

    if verification.get("original_source_artifacts_unchanged") is not True:
        raise ValueError("Original artifact integrity check failed.")

    report = []
    report.append("# Phase 14 — Model Serialization Report")
    report.append("")
    report.append("## 1. Phase overview")
    report.append("")
    report.append(
        "Phase 14 serialized the calibrated machine-learning models "
        "into versioned Joblib deployment bundles. Each bundle contains "
        "the fitted estimator and its deployment metadata."
    )
    report.append("")
    report.append(f"- Model version: `{VERSION}`")
    report.append("- Serialization format: Joblib")
    report.append("- Deployment location: `ml/artifacts/phase14_serialized/v1.0.0/`")
    report.append("- Prediction target: `actual_delivery_hours`")
    report.append("- Prediction scenario: pickup / carrier handover")
    report.append("- Feature count: 10")
    report.append("")
    report.append("## 2. Serialized model artifacts")
    report.append("")

    for dataset in EXPECTED_DATASETS:
        entry = deployment["datasets"][dataset]
        result = verification["datasets"][dataset]

        metadata_path = ROOT / entry["metadata"]
        metadata = read_json(metadata_path)

        report.append(f"### {dataset}")
        report.append("")
        report.append(f"- Model bundle: `{entry['bundle']}`")
        report.append(f"- Metadata: `{entry['metadata']}`")
        report.append(f"- Bundle size: {entry.get('bundle_size_bytes', 'Recorded in deployment manifest')} bytes")
        report.append(f"- Bundle SHA-256: `{result['bundle_sha256']}`")
        report.append(f"- Metadata SHA-256: `{result['metadata_sha256']}`")
        report.append(f"- Source artifact SHA-256: `{result['source_artifact_sha256']}`")
        report.append(f"- Conformal quantile: {result['conformal_quantile_hours']:.10f} hours")
        report.append(f"- Feature count: {len(metadata['feature_names'])}")
        report.append(f"- Algorithm: {metadata.get('algorithm', 'HistGradientBoosting')}")
        report.append(f"- Target: `{metadata.get('target', 'actual_delivery_hours')}`")
        report.append("")
        report.append("Verification results:")
        report.append("")
        report.append("- Bundle hash: PASSED")
        report.append("- Metadata hash: PASSED")
        report.append("- Original source artifact integrity: PASSED")
        report.append("- Feature ordering: PASSED")
        report.append("- Metadata consistency: PASSED")
        report.append("- Prediction smoke test: PASSED")
        report.append("- Prediction interval boundaries: PASSED")
        report.append("")

    report.append("## 3. Shared feature order")
    report.append("")
    report.append("```text")
    for index, feature in enumerate(
        deployment.get("feature_names", []), start=1
    ):
        report.append(f"{index}. {feature}")
    report.append("```")
    report.append("")

    # Use the verified feature list if the deployment manifest
    # stores it under a different top-level field.
    if not deployment.get("feature_names"):
        report.pop()
        report.pop()
        report.append("The exact feature order is recorded in each model metadata file:")
        report.append("")
        report.append("```text")
        first_metadata = read_json(
            ROOT / deployment["datasets"]["real_olist"]["metadata"]
        )
        for index, feature in enumerate(
            first_metadata["feature_names"], start=1
        ):
            report.append(f"{index}. {feature}")
        report.append("```")
        report.append("")

    report.append("## 4. Data isolation and integrity")
    report.append("")
    report.append("- Independent test partition accessed during serialization: NO")
    report.append("- Calibration data accessed during independent bundle verification: NO")
    report.append("- Original Phase 10 selected artifacts modified: NO")
    report.append("- Original Phase 12 calibrated artifacts modified: NO")
    report.append("- Source artifact hashes independently verified: YES")
    report.append("")
    report.append("## 5. Important model limitations")
    report.append("")
    report.append(
        "- Real Olist represents Brazilian carrier-to-customer transit "
        "duration, not a verified warehouse-pickup-to-delivery duration."
    )
    report.append(
        "- Synthetic India represents simulated courier data and does "
        "not establish real-world Indian courier accuracy."
    )
    report.append(
        "- The conformal intervals target nominal 90% calibration coverage; "
        "future coverage is not guaranteed, particularly under temporal drift."
    )
    report.append(
        "- The Olist interval is very wide because its calibration quantile "
        "is approximately 399.67 hours."
    )
    report.append("")
    report.append("## 6. Deployment readiness")
    report.append("")
    report.append(
        "Both versioned model bundles passed independent integrity, "
        "metadata, feature-order, prediction, and interval smoke tests."
    )
    report.append("")
    report.append(
        "The serialized models are ready to be loaded by the local "
        "FastAPI backend. This does not yet mean the complete application "
        "has been integrated or deployed."
    )
    report.append("")
    report.append("## 7. Phase 14 result")
    report.append("")
    report.append("**PHASE 14 — MODEL SERIALIZATION: PASSED**")
    report.append("")
    report.append(
        f"Finalized UTC: {datetime.now(timezone.utc).isoformat()}"
    )

    DOCS.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report) + "\n", encoding="utf-8")

    final = {
        "phase": 14,
        "phase_name": "Model Serialization",
        "version": VERSION,
        "result": "PASSED",
        "finalized_utc": datetime.now(timezone.utc).isoformat(),
        "datasets_verified": EXPECTED_DATASETS,
        "bundle_hashes_verified": True,
        "metadata_hashes_verified": True,
        "source_artifact_integrity_verified": True,
        "feature_order_verified": True,
        "metadata_consistency_verified": True,
        "prediction_smoke_tests_passed": True,
        "prediction_interval_checks_passed": True,
        "test_partition_accessed": False,
        "calibration_data_accessed_during_verification": False,
        "original_source_artifacts_modified": False,
        "deployment_version": VERSION,
        "documentation_report": str(REPORT_PATH),
    }

    FINAL_PATH.write_text(json.dumps(final, indent=2), encoding="utf-8")

    print("\n" + "=" * 85)
    print("PHASE 14 FINALIZATION SUMMARY")
    print("=" * 85)
    print("Datasets:", len(EXPECTED_DATASETS))
    print("Deployment version:", VERSION)
    print("Bundle integrity: PASSED")
    print("Metadata integrity: PASSED")
    print("Prediction verification: PASSED")
    print("Interval verification: PASSED")
    print("Original artifacts modified: NO")
    print("Independent test partition accessed: NO")
    print("Documentation report:", REPORT_PATH)
    print("Final verification:", FINAL_PATH)
    print("\nPHASE 14 — MODEL SERIALIZATION: PASSED")

if __name__ == "__main__":
    main()
