import json
from pathlib import Path

# Script is inside backend; parents[1] is the project root.
project = Path(__file__).resolve().parents[1]
root = project / "ml" / "artifacts" / "phase14_serialized" / "v1.0.0"

print(f"Project root: {project}")
print(f"Artifact root: {root}")

print("\n========== PHASE 14 DEPLOYMENT MANIFEST ==========")

manifest_path = root / "deployment_manifest.json"

if not manifest_path.exists():
    raise FileNotFoundError(
        f"Deployment manifest not found: {manifest_path}"
    )

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
print(json.dumps(manifest, indent=2, default=str))

for dataset in ("real_olist", "synthetic_india"):
    print(f"\n========== {dataset.upper()} METADATA ==========")

    metadata_path = root / dataset / "model_metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {metadata_path}"
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    print(json.dumps(metadata, indent=2, default=str))

    bundle_path = root / dataset / "model_bundle.joblib"

    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {bundle_path}"
        )

    print(f"Artifact exists: {bundle_path}")
    print(f"Artifact size: {bundle_path.stat().st_size:,} bytes")

print("\nPHASE 14 METADATA INSPECTION PASSED")
