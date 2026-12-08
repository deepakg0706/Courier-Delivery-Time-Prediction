from pathlib import Path

script = Path(r"C:\Projects\Courier-Delivery-Time-Prediction\dataset\eda_synthetic.py")
content = script.read_text(encoding="utf-8")

old_checks = [
    'df["dataset_source"] == "synthetic"',
    "df['dataset_source'] == 'synthetic'",
]

new_checks = [
    'df["dataset_source"] == "synthetic_india"',
    "df['dataset_source'] == 'synthetic_india'",
]

for old, new in zip(old_checks, new_checks):
    count = content.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected exactly one occurrence of {old!r}; found {count}. "
            "File was not modified."
        )

    content = content.replace(old, new, 1)
    print(f"Corrected: {old} -> {new}")

script.write_text(content, encoding="utf-8")

verified = script.read_text(encoding="utf-8")

for old in old_checks:
    if old in verified:
        raise RuntimeError(f"Old validation check remains: {old}")

for new in new_checks:
    if new not in verified:
        raise RuntimeError(f"Corrected validation check missing: {new}")

print("\nBoth validation checks corrected and saved.")
