"""Integrate authentication and prediction history.

Revision ID: 980c92829f97
Revises: 7e9b289cdb4c
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "980c92829f97"
down_revision: Union[str, Sequence[str], None] = "7e9b289cdb4c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Apply shipment, model registry, and prediction-history changes."""

    # ---------------------------------------------------------
    # MODEL VERSION COLUMNS
    # ---------------------------------------------------------

    op.add_column(
        "model_versions",
        sa.Column("dataset_source", sa.String(length=30), nullable=False),
    )
    op.add_column(
        "model_versions",
        sa.Column("prediction_target", sa.String(length=100), nullable=False),
    )
    op.add_column(
        "model_versions",
        sa.Column("prediction_scenario", sa.String(length=100), nullable=False),
    )
    op.add_column(
        "model_versions",
        sa.Column("interval_method", sa.String(length=100), nullable=False),
    )
    op.add_column(
        "model_versions",
        sa.Column("target_coverage", sa.Numeric(precision=5, scale=2), nullable=False),
    )
    op.add_column(
        "model_versions",
        sa.Column(
            "conformal_quantile_hours",
            sa.Numeric(precision=16, scale=8),
            nullable=False,
        ),
    )

    # Replace global version-name uniqueness with dataset-specific uniqueness.
    op.drop_index(
        op.f("ix_model_versions_version_name"),
        table_name="model_versions",
    )
    op.create_index(
        "ix_model_versions_version_name",
        "model_versions",
        ["version_name"],
        unique=False,
    )
    op.create_unique_constraint(
        "uq_model_versions_dataset_version",
        "model_versions",
        ["dataset_source", "version_name"],
    )

    # Model registry validation constraints.
    op.create_check_constraint(
        "ck_model_versions_dataset_source",
        "model_versions",
        "dataset_source IN ('real_olist', 'synthetic_india')",
    )
    op.create_check_constraint(
        "ck_model_versions_target_coverage",
        "model_versions",
        "target_coverage > 0 AND target_coverage <= 100",
    )
    op.create_check_constraint(
        "ck_model_versions_quantile_nonnegative",
        "model_versions",
        "conformal_quantile_hours >= 0",
    )

    # ---------------------------------------------------------
    # PREDICTION FEATURE SNAPSHOT
    # ---------------------------------------------------------

    op.add_column(
        "predictions",
        sa.Column(
            "feature_snapshot",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
    )

    # ---------------------------------------------------------
    # SHIPMENT RAW INPUT COLUMNS
    # ---------------------------------------------------------

    op.add_column(
        "shipments",
        sa.Column("dataset_source", sa.String(length=30), nullable=False),
    )
    op.add_column(
        "shipments",
        sa.Column("pickup_state", sa.String(length=120), nullable=False),
    )
    op.add_column(
        "shipments",
        sa.Column("destination_state", sa.String(length=120), nullable=False),
    )
    op.add_column(
        "shipments",
        sa.Column("item_count", sa.Integer(), nullable=False),
    )
    op.add_column(
        "shipments",
        sa.Column("package_weight_kg", sa.Numeric(precision=10, scale=3), nullable=True),
    )
    op.add_column(
        "shipments",
        sa.Column("package_volume_cm3", sa.Numeric(precision=14, scale=2), nullable=True),
    )
    op.add_column(
        "shipments",
        sa.Column(
            "purchase_to_carrier_hours",
            sa.Numeric(precision=12, scale=4),
            nullable=True,
        ),
    )

    # Shipment validation constraints.
    op.create_check_constraint(
        "ck_shipments_dataset_source",
        "shipments",
        "dataset_source IN ('real_olist', 'synthetic_india')",
    )
    op.create_check_constraint(
        "ck_shipments_item_count_positive",
        "shipments",
        "item_count > 0",
    )
    op.create_check_constraint(
        "ck_shipments_weight_nonnegative",
        "shipments",
        "package_weight_kg IS NULL OR package_weight_kg >= 0",
    )
    op.create_check_constraint(
        "ck_shipments_volume_positive",
        "shipments",
        "package_volume_cm3 IS NULL OR package_volume_cm3 > 0",
    )
    op.create_check_constraint(
        "ck_shipments_purchase_carrier_nonnegative",
        "shipments",
        "purchase_to_carrier_hours IS NULL OR purchase_to_carrier_hours >= 0",
    )

    # ---------------------------------------------------------
    # SEED COURIER TYPES
    # ---------------------------------------------------------

    courier_types = sa.table(
        "courier_types",
        sa.column("name", sa.String(length=50)),
        sa.column("description", sa.Text()),
        sa.column("is_active", sa.Boolean()),
    )

    op.bulk_insert(
        courier_types,
        [
            {
                "name": "Standard",
                "description": "Standard delivery service category.",
                "is_active": True,
            },
            {
                "name": "Express",
                "description": "Faster delivery service category.",
                "is_active": True,
            },
            {
                "name": "Same Day",
                "description": "Same-day delivery service category.",
                "is_active": True,
            },
        ],
    )

    # ---------------------------------------------------------
    # SEED PHASE 14 MODEL REGISTRY
    # ---------------------------------------------------------

    model_versions = sa.table(
        "model_versions",
        sa.column("dataset_source", sa.String(length=30)),
        sa.column("version_name", sa.String(length=100)),
        sa.column("algorithm", sa.String(length=100)),
        sa.column("artifact_path", sa.Text()),
        sa.column("prediction_target", sa.String(length=100)),
        sa.column("prediction_scenario", sa.String(length=100)),
        sa.column("interval_method", sa.String(length=100)),
        sa.column("target_coverage", sa.Numeric(precision=5, scale=2)),
        sa.column(
            "conformal_quantile_hours",
            sa.Numeric(precision=16, scale=8),
        ),
        sa.column("mae", sa.Numeric(precision=12, scale=4)),
        sa.column("rmse", sa.Numeric(precision=12, scale=4)),
        sa.column("r2_score", sa.Numeric(precision=10, scale=4)),
        sa.column("is_active", sa.Boolean()),
    )

    op.bulk_insert(
        model_versions,
        [
            {
                "dataset_source": "real_olist",
                "version_name": "1.0.0",
                "algorithm": "HistGradientBoostingRegressor",
                "artifact_path": "ml/artifacts/phase14_serialized/v1.0.0/real_olist/model_bundle.joblib",
                "prediction_target": "actual_delivery_hours",
                "prediction_scenario": "at_pickup_or_carrier_handover",
                "interval_method": "chronological_split_conformal",
                "target_coverage": 90.00,
                "conformal_quantile_hours": 399.66683518,
                "mae": 95.3850,
                "rmse": 150.9947,
                "r2_score": 0.2104,
                "is_active": True,
            },
            {
                "dataset_source": "synthetic_india",
                "version_name": "1.0.0",
                "algorithm": "HistGradientBoostingRegressor",
                "artifact_path": "ml/artifacts/phase14_serialized/v1.0.0/synthetic_india/model_bundle.joblib",
                "prediction_target": "actual_delivery_hours",
                "prediction_scenario": "at_pickup_or_carrier_handover",
                "interval_method": "chronological_split_conformal",
                "target_coverage": 90.00,
                "conformal_quantile_hours": 38.73776893,
                "mae": 17.4764,
                "rmse": 24.8243,
                "r2_score": 0.4724,
                "is_active": True,
            },
        ],
    )


def downgrade() -> None:
    """Remove seed records and reverse the schema changes."""

    # Remove seeded model versions first.
    op.execute(
        sa.text(
            """
            DELETE FROM model_versions
            WHERE dataset_source IN ('real_olist', 'synthetic_india')
              AND version_name = '1.0.0'
            """
        )
    )

    # Remove seeded courier types.
    # This will correctly fail if shipments still reference these rows.
    op.execute(
        sa.text(
            """
            DELETE FROM courier_types
            WHERE name IN ('Standard', 'Express', 'Same Day')
            """
        )
    )

    # Shipment constraints.
    op.drop_constraint(
        "ck_shipments_purchase_carrier_nonnegative",
        "shipments",
        type_="check",
    )
    op.drop_constraint(
        "ck_shipments_volume_positive",
        "shipments",
        type_="check",
    )
    op.drop_constraint(
        "ck_shipments_weight_nonnegative",
        "shipments",
        type_="check",
    )
    op.drop_constraint(
        "ck_shipments_item_count_positive",
        "shipments",
        type_="check",
    )
    op.drop_constraint(
        "ck_shipments_dataset_source",
        "shipments",
        type_="check",
    )

    # Shipment columns.
    op.drop_column("shipments", "purchase_to_carrier_hours")
    op.drop_column("shipments", "package_volume_cm3")
    op.drop_column("shipments", "package_weight_kg")
    op.drop_column("shipments", "item_count")
    op.drop_column("shipments", "destination_state")
    op.drop_column("shipments", "pickup_state")
    op.drop_column("shipments", "dataset_source")

    # Prediction column.
    op.drop_column("predictions", "feature_snapshot")

    # Model-version constraints.
    op.drop_constraint(
        "ck_model_versions_quantile_nonnegative",
        "model_versions",
        type_="check",
    )
    op.drop_constraint(
        "ck_model_versions_target_coverage",
        "model_versions",
        type_="check",
    )
    op.drop_constraint(
        "ck_model_versions_dataset_source",
        "model_versions",
        type_="check",
    )

    op.drop_constraint(
        "uq_model_versions_dataset_version",
        "model_versions",
        type_="unique",
    )

    # Restore original globally unique version-name index.
    op.drop_index(
        "ix_model_versions_version_name",
        table_name="model_versions",
    )
    op.create_index(
        op.f("ix_model_versions_version_name"),
        "model_versions",
        ["version_name"],
        unique=True,
    )

    # Model-version columns.
    op.drop_column("model_versions", "conformal_quantile_hours")
    op.drop_column("model_versions", "target_coverage")
    op.drop_column("model_versions", "interval_method")
    op.drop_column("model_versions", "prediction_scenario")
    op.drop_column("model_versions", "prediction_target")
    op.drop_column("model_versions", "dataset_source")
