from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Numeric,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


class Prediction(Base):
    __tablename__ = "predictions"

    __table_args__ = (
        CheckConstraint(
            "predicted_delivery_hours >= 0",
            name="ck_predictions_duration_nonnegative",
        ),
        CheckConstraint(
            "lower_interval_hours >= 0",
            name="ck_predictions_lower_nonnegative",
        ),
        CheckConstraint(
            "upper_interval_hours >= lower_interval_hours",
            name="ck_predictions_interval_order",
        ),
        CheckConstraint(
            "interval_coverage > 0 AND interval_coverage <= 100",
            name="ck_predictions_interval_coverage",
        ),
        Index("ix_predictions_created_at", "created_at"),
    )

    prediction_id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )
    shipment_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("shipments.shipment_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_version_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey(
            "model_versions.model_version_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    feature_snapshot: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False
    )

    predicted_delivery_hours: Mapped[float] = mapped_column(
        Numeric(10, 2), nullable=False
    )
    expected_delivery_datetime: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    lower_interval_hours: Mapped[float] = mapped_column(
        Numeric(10, 2), nullable=False
    )
    upper_interval_hours: Mapped[float] = mapped_column(
        Numeric(10, 2), nullable=False
    )
    interval_coverage: Mapped[float] = mapped_column(
        Numeric(5, 2), nullable=False
    )
    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    shipment: Mapped["Shipment"] = relationship(
        back_populates="predictions"
    )
    model_version: Mapped["ModelVersion"] = relationship(
        back_populates="predictions"
    )
    prediction_logs: Mapped[list["PredictionLog"]] = relationship(
        back_populates="prediction",
        cascade="all, delete-orphan",
    )
