from pathlib import Path
import json

ROOT = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

print("=" * 90)
print("PHASE 9 TRAINING REPORTS")
print("=" * 90)

report_paths = [
    ROOT / "ml/training/results/phase9/real_olist/training_report.json",
    ROOT / "ml/training/results/phase9/synthetic_india/training_report.json",
]

for path in report_paths:
    print(f"\nREPORT: {path.relative_to(ROOT)}")
    if not path.exists():
        print("MISSING")
        continue

    data = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(data, indent=2))

print("\n" + "=" * 90)
print("PROJECT DATA DIRECTORIES")
print("=" * 90)

search_roots = [
    ROOT / "ml/data",
    ROOT / "ml/training",
    ROOT / "dataset/processed",
]

extensions = {
    ".csv", ".parquet", ".feather", ".pkl", ".pickle",
    ".joblib", ".json", ".npy", ".npz"
}

for directory in search_roots:
    print(f"\nDIRECTORY: {directory.relative_to(ROOT)}")

    if not directory.exists():
        print("Does not exist")
        continue

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in extensions:
            continue

        # Avoid listing large result/artifact trees already inspected.
        if "artifacts" in path.parts:
            continue

        print(
            f"{path.relative_to(ROOT)}"
            f" | {path.stat().st_size:,} bytes"
        )

print("\n" + "=" * 90)
print("SPLIT-RELATED PYTHON SCRIPTS")
print("=" * 90)

for path in sorted((ROOT / "ml").rglob("*.py")):
    name = path.name.lower()
    if any(term in name for term in ("split", "train", "prepare", "dataset")):
        print(path.relative_to(ROOT))

print("\nSPLIT FILE DISCOVERY COMPLETED")
