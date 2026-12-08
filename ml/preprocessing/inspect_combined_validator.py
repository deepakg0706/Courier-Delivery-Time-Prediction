from pathlib import Path

project = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

files = [
    project / "ml/preprocessing/validate_processed_datasets.py",
    project / "dataset/processed/preprocessing/real_olist_preprocessing_report.txt",
    project / "dataset/processed/preprocessing/synthetic_preprocessing_report.txt",
]

for path in files:
    print("\n" + "=" * 90)
    print("FILE:", path)
    print("EXISTS:", path.exists())
    print("=" * 90)

    if path.exists():
        print(path.read_text(encoding="utf-8"))
    else:
        print("FILE NOT FOUND")
