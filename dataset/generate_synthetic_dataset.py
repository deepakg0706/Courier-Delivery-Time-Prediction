from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "dataset" / "raw" / "synthetic"
OUTPUT_FILE = OUTPUT_DIR / "synthetic_courier_shipments.csv"

RECORD_COUNT = 50_000
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# INDIAN CITY REFERENCE DATA
# city, state, latitude, longitude
# ============================================================

CITIES = [
    ("Chennai", "Tamil Nadu", 13.0827, 80.2707),
    ("Coimbatore", "Tamil Nadu", 11.0168, 76.9558),
    ("Madurai", "Tamil Nadu", 9.9252, 78.1198),
    ("Tiruchirappalli", "Tamil Nadu", 10.7905, 78.7047),
    ("Salem", "Tamil Nadu", 11.6643, 78.1460),
    ("Bengaluru", "Karnataka", 12.9716, 77.5946),
    ("Mysuru", "Karnataka", 12.2958, 76.6394),
    ("Hyderabad", "Telangana", 17.3850, 78.4867),
    ("Vijayawada", "Andhra Pradesh", 16.5062, 80.6480),
    ("Visakhapatnam", "Andhra Pradesh", 17.6868, 83.2185),
    ("Mumbai", "Maharashtra", 19.0760, 72.8777),
    ("Pune", "Maharashtra", 18.5204, 73.8567),
    ("Nagpur", "Maharashtra", 21.1458, 79.0882),
    ("Ahmedabad", "Gujarat", 23.0225, 72.5714),
    ("Jaipur", "Rajasthan", 26.9124, 75.7873),
    ("New Delhi", "Delhi", 28.6139, 77.2090),
    ("Lucknow", "Uttar Pradesh", 26.8467, 80.9462),
    ("Kanpur", "Uttar Pradesh", 26.4499, 80.3319),
    ("Bhopal", "Madhya Pradesh", 23.2599, 77.4126),
    ("Indore", "Madhya Pradesh", 22.7196, 75.8577),
    ("Kochi", "Kerala", 9.9312, 76.2673),
    ("Thiruvananthapuram", "Kerala", 8.5241, 76.9366),
    ("Kolkata", "West Bengal", 22.5726, 88.3639),
    ("Guwahati", "Assam", 26.1445, 91.7362),
    ("Bhubaneswar", "Odisha", 20.2961, 85.8245),
]

city_names = np.array([city[0] for city in CITIES], dtype=object)
city_states = np.array([city[1] for city in CITIES], dtype=object)
city_latitudes = np.array([city[2] for city in CITIES], dtype=float)
city_longitudes = np.array([city[3] for city in CITIES], dtype=float)

city_count = len(CITIES)


# ============================================================
# GEOGRAPHIC DISTANCE
# Haversine distance gives straight-line distance.
# A detour factor approximates a longer delivery route.
# ============================================================

def haversine_km(lat1, lon1, lat2, lon2):
    earth_radius_km = 6371.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    return 2 * earth_radius_km * np.arcsin(np.sqrt(a))


# ============================================================
# GENERATE ROUTES
# ============================================================

# Generate a controlled route distribution:
# 40% same-state and 60% cross-state.
same_state_route = rng.random(RECORD_COUNT) < 0.40

# Same-state routes require at least two different cities in that state.
eligible_same_state_origins = np.array([
    i
    for i in range(city_count)
    if np.sum(city_states == city_states[i]) >= 2
])

origin_indices = rng.integers(0, city_count, RECORD_COUNT)

same_state_rows = np.flatnonzero(same_state_route)
cross_state_rows = np.flatnonzero(~same_state_route)

# Choose eligible origins for same-state routes.
origin_indices[same_state_rows] = rng.choice(
    eligible_same_state_origins,
    size=len(same_state_rows),
)

destination_indices = np.empty(RECORD_COUNT, dtype=int)

# Precompute valid destination choices for each origin.
same_state_destinations = {
    i: np.flatnonzero(
        (city_states == city_states[i])
        & (np.arange(city_count) != i)
    )
    for i in range(city_count)
}

cross_state_destinations = {
    i: np.flatnonzero(city_states != city_states[i])
    for i in range(city_count)
}

# Select a different city in the same state.
for row_index in same_state_rows:
    origin_index = origin_indices[row_index]
    destination_indices[row_index] = rng.choice(
        same_state_destinations[origin_index]
    )

# Select a city in a different state.
for row_index in cross_state_rows:
    origin_index = origin_indices[row_index]
    destination_indices[row_index] = rng.choice(
        cross_state_destinations[origin_index]
    )

origin_city = city_names[origin_indices]
destination_city = city_names[destination_indices]

origin_state = city_states[origin_indices]
destination_state = city_states[destination_indices]

origin_lat = city_latitudes[origin_indices]
origin_lon = city_longitudes[origin_indices]

destination_lat = city_latitudes[destination_indices]
destination_lon = city_longitudes[destination_indices]

straight_line_distance = haversine_km(
    origin_lat,
    origin_lon,
    destination_lat,
    destination_lon,
)

route_detour_factor = rng.uniform(1.15, 1.55, RECORD_COUNT)

distance_km = np.maximum(
    straight_line_distance * route_detour_factor,
    2.0,
)

is_cross_state = origin_state != destination_state


# ============================================================
# GENERATE PACKAGE CHARACTERISTICS
# ============================================================

package_weight_kg = np.clip(
    rng.lognormal(mean=1.0, sigma=0.9, size=RECORD_COUNT),
    0.1,
    50.0,
)

package_length_cm = rng.lognormal(
    mean=3.2,
    sigma=0.45,
    size=RECORD_COUNT,
)

package_width_cm = rng.lognormal(
    mean=2.8,
    sigma=0.40,
    size=RECORD_COUNT,
)

package_height_cm = rng.lognormal(
    mean=2.5,
    sigma=0.45,
    size=RECORD_COUNT,
)

package_volume_cm3 = (
    package_length_cm
    * package_width_cm
    * package_height_cm
)

item_count = rng.integers(1, 7, RECORD_COUNT)


# ============================================================
# GENERATE PICKUP AND PROCESSING TIMES
# ============================================================

pickup_start = pd.Timestamp("2025-01-01 00:00:00")

pickup_offsets_seconds = rng.integers(
    0,
    730 * 24 * 60 * 60,
    RECORD_COUNT,
)

pickup_datetime = (
    pickup_start
    + pd.to_timedelta(pickup_offsets_seconds, unit="s")
)

purchase_to_carrier_hours = np.clip(
    rng.lognormal(mean=1.5, sigma=0.75, size=RECORD_COUNT),
    0.25,
    96.0,
)

purchase_datetime = (
    pickup_datetime
    - pd.to_timedelta(purchase_to_carrier_hours, unit="h")
)

pickup_hour = pickup_datetime.hour.to_numpy()
pickup_day_of_week = pickup_datetime.dayofweek.to_numpy()

is_weekend = pickup_day_of_week >= 5


# ============================================================
# GENERATE DELIVERY DURATION
# This is simulated data, not measured courier performance.
# ============================================================

base_duration = (
    5.0
    + distance_km / 32.0
    + is_cross_state.astype(float) * 8.0
    + package_weight_kg * 0.18
    + package_volume_cm3 / 50000.0 * 0.8
    + item_count * 0.35
    + is_weekend.astype(float) * 2.0
)

# Add a modest pickup-hour operational effect.
peak_hour_effect = np.where(
    np.isin(pickup_hour, [8, 9, 10, 17, 18, 19]),
    1.12,
    1.0,
)

random_delivery_variation = rng.lognormal(
    mean=0.0,
    sigma=0.25,
    size=RECORD_COUNT,
)

actual_delivery_hours = (
    base_duration
    * peak_hour_effect
    * random_delivery_variation
)

actual_delivery_hours = np.clip(
    actual_delivery_hours,
    1.0,
    240.0,
)

actual_delivery_datetime = (
    pickup_datetime
    + pd.to_timedelta(actual_delivery_hours, unit="h")
)


# ============================================================
# GENERATE FREIGHT VALUE
# Metadata only; excluded from shared model predictors.
# Currency: INR
# ============================================================

freight_value = (
    25.0
    + distance_km * 0.45
    + package_weight_kg * 12.0
    + rng.uniform(5.0, 100.0, RECORD_COUNT)
)


# ============================================================
# BUILD DATASET
# ============================================================

df = pd.DataFrame({
    "shipment_id": [
        f"SYN-{i:06d}"
        for i in range(1, RECORD_COUNT + 1)
    ],
    "dataset_source": "synthetic_india",
    "origin_city": origin_city,
    "origin_state": origin_state,
    "destination_city": destination_city,
    "destination_state": destination_state,
    "country_code": "IN",
    "distance_km": distance_km,
    "package_weight_kg": package_weight_kg,
    "package_volume_cm3": package_volume_cm3,
    "item_count": item_count,
    "freight_value": freight_value,
    "purchase_datetime": purchase_datetime,
    "purchase_to_carrier_hours": purchase_to_carrier_hours,
    "pickup_datetime": pickup_datetime,
    "pickup_hour": pickup_hour,
    "pickup_day_of_week": pickup_day_of_week,
    "is_weekend": is_weekend,
    "is_cross_state": is_cross_state,
    "actual_delivery_datetime": actual_delivery_datetime,
    "actual_delivery_hours": actual_delivery_hours,
})


# ============================================================
# DATA QUALITY VALIDATION
# ============================================================

assert len(df) == RECORD_COUNT, "Incorrect record count."

assert df["shipment_id"].is_unique, "Duplicate shipment IDs found."

assert df["shipment_id"].notna().all(), "Missing shipment IDs."

assert df["actual_delivery_hours"].notna().all(), (
    "Missing target values found."
)

assert (df["actual_delivery_hours"] > 0).all(), (
    "Non-positive delivery durations found."
)

assert (
    df["actual_delivery_datetime"] > df["pickup_datetime"]
).all(), "Invalid pickup/delivery chronology."

assert (
    df["purchase_datetime"] < df["pickup_datetime"]
).all(), "Invalid purchase/pickup chronology."

assert (df["distance_km"] > 0).all(), "Invalid distances."

assert (df["package_weight_kg"] > 0).all(), "Invalid package weights."

assert (df["package_volume_cm3"] > 0).all(), "Invalid package volumes."

assert (df["item_count"] >= 1).all(), "Invalid item counts."

assert df["country_code"].eq("IN").all(), "Invalid country codes."

assert df["dataset_source"].eq("synthetic_india").all(), (
    "Invalid dataset source labels."
)

numeric_columns = [
    "distance_km",
    "package_weight_kg",
    "package_volume_cm3",
    "item_count",
    "purchase_to_carrier_hours",
    "actual_delivery_hours",
]

assert np.isfinite(df[numeric_columns].to_numpy()).all(), (
    "Infinite or invalid numeric values found."
)

assert not df.isna().any().any(), "Missing values found."


# ============================================================
# SAVE DATASET
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8",
)

print("\n===== SYNTHETIC DATASET GENERATED =====")
print(f"Output file: {OUTPUT_FILE}")
print(f"Records: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Random seed: {RANDOM_SEED}")

print("\n===== TARGET SUMMARY (HOURS) =====")
print(df["actual_delivery_hours"].describe().round(2))

print("\n===== DATA QUALITY =====")
print(f"Unique shipment IDs: {df['shipment_id'].nunique():,}")
print(f"Missing values: {int(df.isna().sum().sum())}")
print(f"Non-positive targets: {(df['actual_delivery_hours'] <= 0).sum()}")
print(f"Duplicate rows: {int(df.duplicated().sum())}")

print("\n===== DATASET PREVIEW =====")
print(df.head(5).to_string(index=False))

print("\n===== GENERATION COMPLETED SUCCESSFULLY =====")
