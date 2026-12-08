import json
from pathlib import Path
import joblib

project = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
bundle_root = project / "ml" / "artifacts" / "phase14_serialized" / "v1.0.0"

def inspect_value(value, name, indent="  "):
    print(f"{indent}{name}: {type(value).__name__}")
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, dict):
                print(f"{indent}  {key}: dict")
                for subkey in item:
                    print(f"{indent}    - {subkey}")
            elif isinstance(item, (list, tuple)):
                print(f"{indent}  {key}: {type(item).__name__}, length={len(item)}")
                if item and all(isinstance(x, str) for x in item):
                    print(f"{indent}    values={list(item)}")
            else:
                print(f"{indent}  {key}: {item}")

for dataset in ("real_olist", "synthetic_india"):
    folder = bundle_root / dataset
    bundle_path = folder / "model_bundle.joblib"
    metadata_path = folder / "model_metadata.json"

    print("\n" + "=" * 75)
    print("DATASET:", dataset)
    print("=" * 75)

    if not bundle_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Missing bundle or metadata for {dataset}")

    bundle = joblib.load(bundle_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    print("\nBUNDLE TOP-LEVEL STRUCTURE")
    if isinstance(bundle, dict):
        for key, value in bundle.items():
            inspect_value(value, key)
    else:
        print("Bundle type:", type(bundle).__name__)

    print("\nMODEL METADATA")
    inspect_value(metadata, "metadata", indent="")

    print("\nSELECTED METADATA VALUES")
    for key in (
        "model_version",
        "dataset",
        "target",
        "prediction_scenario",
        "features",
        "feature_names",
        "q90",
        "conformal_quantile",
        "interval_method",
        "transformation",
    ):
        if key in metadata:
            print(f"{key}: {metadata[key]}")

    print("\nBUNDLE INSPECTION COMPLETED:", dataset)

print("\nALL PHASE 14 BUNDLE STRUCTURE CHECKS COMPLETED")
