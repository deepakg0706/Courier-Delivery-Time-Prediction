from pathlib import Path

root = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")
docs = root / "documentation"

checks = {
    "COMBINED_EDA_FINDINGS.md": [
        "Negative delivery-target durations: 23",
        "165 negative purchase-to-carrier feature durations",
        "Phase 7 - Data Preprocessing: complete",
        "Phase 8 - Feature Engineering.",
    ],
    "REAL_OLIST_EDA_FINDINGS.md": [
        "Preprocessing timestamp anomaly investigation",
        "Source-confirmed negative purchase-to-carrier durations: 165",
        "These 165 feature anomalies are distinct",
    ],
    "DATASET_FEATURE_COMPATIBILITY.md": [
        "165 source-confirmed negative values",
        "Real Olist preprocessing anomaly policy",
        "Original timestamps and valid delivery targets are retained",
    ],
}

for filename, phrases in checks.items():
    path = docs / filename
    content = path.read_text(encoding="utf-8")

    print(f"\n{filename}")

    for phrase in phrases:
        if phrase not in content:
            raise AssertionError(f"Missing documentation text: {phrase}")
        print("PASSED:", phrase)

    backups = [
        path.with_suffix(path.suffix + ".before_phase7_update.bak"),
        path.with_suffix(path.suffix + ".before_phase7_repair.bak"),
    ]

    if not any(backup.exists() for backup in backups):
        raise AssertionError(f"No backup found for {filename}")

print("\nPHASE 7 DOCUMENTATION VERIFICATION PASSED.")
