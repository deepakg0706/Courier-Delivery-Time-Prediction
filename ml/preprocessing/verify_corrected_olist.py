import pandas as pd
from pathlib import Path

path = Path(
    r"C:\Projects\Courier-Delivery-Time-Prediction\dataset\processed\preprocessing\real_olist_processed.csv"
)

df = pd.read_csv(path)

print("Records:", len(df))
print("Negative feature values:", int((df["purchase_to_carrier_hours"] < 0).sum()))
print("Missing purchase-to-carrier values:", int(df["purchase_to_carrier_hours"].isna().sum()))
print("Missing delivery targets:", int(df["actual_delivery_hours"].isna().sum()))
print("Minimum non-missing feature:", df["purchase_to_carrier_hours"].min())
print("Minimum delivery target:", df["actual_delivery_hours"].min())

assert len(df) == 96437
assert not (df["purchase_to_carrier_hours"].dropna() < 0).any()
assert df["purchase_to_carrier_hours"].isna().sum() == 165
assert df["actual_delivery_hours"].notna().all()
assert (df["actual_delivery_hours"] > 0).all()

print("\nCORRECTED OLIST OUTPUT VERIFIED.")
