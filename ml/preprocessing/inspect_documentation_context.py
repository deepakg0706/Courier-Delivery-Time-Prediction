from pathlib import Path

root = Path(r"C:\Projects\Courier-Delivery-Time-Prediction")

sections = {
    "COMBINED_EDA_FINDINGS.md": [(104, 120), (340, 360)],
    "REAL_OLIST_EDA_FINDINGS.md": [(15, 35), (45, 65), (100, 125)],
    "DATASET_FEATURE_COMPATIBILITY.md": [(90, 130)],
}

for filename, ranges in sections.items():
    path = root / "documentation" / filename
    print("\n" + "=" * 85)
    print(filename)
    print("=" * 85)

    lines = path.read_text(encoding="utf-8").splitlines()

    for start, end in ranges:
        print(f"\n--- Lines {start}-{end} ---")
        for i in range(start - 1, min(end, len(lines))):
            print(f"{i + 1}: {lines[i]}")
