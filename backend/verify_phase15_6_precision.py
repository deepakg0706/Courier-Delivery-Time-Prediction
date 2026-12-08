from sqlalchemy import UniqueConstraint

from app.database.base import Base
from app import models

shipment = Base.metadata.tables["shipments"]
model_version = Base.metadata.tables["model_versions"]
prediction = Base.metadata.tables["predictions"]

assert {
    "dataset_source", "pickup_state", "destination_state",
    "item_count", "package_weight_kg", "package_volume_cm3",
    "purchase_to_carrier_hours"
}.issubset(set(shipment.columns.keys()))

assert {
    "dataset_source", "prediction_target", "prediction_scenario",
    "interval_method", "target_coverage", "conformal_quantile_hours"
}.issubset(set(model_version.columns.keys()))

assert model_version.c.conformal_quantile_hours.type.precision == 16
assert model_version.c.conformal_quantile_hours.type.scale == 8

assert prediction.c.feature_snapshot.nullable is False

assert any(
    isinstance(c, UniqueConstraint)
    and {col.name for col in c.columns}
       == {"dataset_source", "version_name"}
    for c in model_version.constraints
)

print("Conformal quantile precision: Numeric(16, 8) PASSED")
print("Dataset-specific version uniqueness: PASSED")
print("Shipment metadata: PASSED")
print("Prediction feature snapshot: PASSED")
print("PHASE 15.6 MODEL VALIDATION PASSED")
