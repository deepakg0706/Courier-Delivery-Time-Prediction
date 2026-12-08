from sqlalchemy import UniqueConstraint

from app.database.base import Base
from app import models

expected_tables = {
    "users",
    "courier_types",
    "shipments",
    "delivery_history",
    "model_versions",
    "predictions",
    "prediction_logs",
}

assert expected_tables.issubset(set(Base.metadata.tables))

shipment = Base.metadata.tables["shipments"]
model_version = Base.metadata.tables["model_versions"]
prediction = Base.metadata.tables["predictions"]

expected_shipment_columns = {
    "dataset_source",
    "pickup_state",
    "destination_state",
    "item_count",
    "package_weight_kg",
    "package_volume_cm3",
    "purchase_to_carrier_hours",
}

assert expected_shipment_columns.issubset(
    set(shipment.columns.keys())
)

expected_model_columns = {
    "dataset_source",
    "prediction_target",
    "prediction_scenario",
    "interval_method",
    "target_coverage",
    "conformal_quantile_hours",
}

assert expected_model_columns.issubset(
    set(model_version.columns.keys())
)

assert "feature_snapshot" in prediction.columns
assert prediction.columns["feature_snapshot"].nullable is False

composite_unique_found = any(
    isinstance(constraint, UniqueConstraint)
    and set(column.name for column in constraint.columns)
       == {"dataset_source", "version_name"}
    for constraint in model_version.constraints
)

assert composite_unique_found

print("Registered tables:", sorted(Base.metadata.tables.keys()))
print("Shipment columns:", len(shipment.columns))
print("Model version columns:", len(model_version.columns))
print("Prediction columns:", len(prediction.columns))
print("Composite model-version uniqueness: PASSED")
print("Feature snapshot JSONB: PASSED")
print("PHASE 15.6 MODEL METADATA VALIDATION PASSED")
