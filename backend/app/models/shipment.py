from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    Numeric,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


class Shipment(Base):
    __tablename__ = "shipments"

    __table_args__ = (
        CheckConstraint(
            "shipment_status IN "
            "('created', 'in_transit', 'delivered', 'cancelled')",
            name="ck_shipments_status",
        ),
        CheckConstraint(
            "distance_km IS NULL OR distance_km >= 0",
            name="ck_shipments_distance_nonnegative",
        ),
        CheckConstraint(
            "dataset_source IN ('real_olist', 'synthetic_india')",
            name="ck_shipments_dataset_source",
        ),
        CheckConstraint(
            "item_count > 0",
            name="ck_shipments_item_count_positive",
        ),
        CheckConstraint(
            "package_weight_kg IS NULL OR package_weight_kg >= 0",
            name="ck_shipments_weight_nonnegative",
        ),
        CheckConstraint(
            "package_volume_cm3 IS NULL OR package_volume_cm3 > 0",
            name="ck_shipments_volume_positive",
        ),
        CheckConstraint(
            "purchase_to_carrier_hours IS NULL "
            "OR purchase_to_carrier_hours >= 0",
            name="ck_shipments_purchase_carrier_nonnegative",
        ),
        Index("ix_shipments_pickup_datetime", "pickup_datetime"),
        Index("ix_shipments_shipment_status", "shipment_status"),
    )

    shipment_id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.user_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    courier_type_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("courier_types.courier_type_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    dataset_source: Mapped[str] = mapped_column(
        String(30), nullable=False
    )
    pickup_city: Mapped[str] = mapped_column(
        String(120), nullable=False
    )
    destination_city: Mapped[str] = mapped_column(
        String(120), nullable=False
    )
    pickup_state: Mapped[str] = mapped_column(
        String(120), nullable=False
    )
    destination_state: Mapped[str] = mapped_column(
        String(120), nullable=False
    )

    item_count: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    package_weight_kg: Mapped[float | None] = mapped_column(
        Numeric(10, 3), nullable=True
    )
    package_volume_cm3: Mapped[float | None] = mapped_column(
        Numeric(14, 2), nullable=True
    )
    purchase_to_carrier_hours: Mapped[float | None] = mapped_column(
        Numeric(12, 4), nullable=True
    )

    distance_km: Mapped[float | None] = mapped_column(
        Numeric(10, 2), nullable=True
    )
    pickup_datetime: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    shipment_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="created",
        server_default="created",
    )
    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    user: Mapped["User"] = relationship(
        back_populates="shipments"
    )
    courier_type: Mapped["CourierType"] = relationship(
        back_populates="shipments"
    )
    delivery_history: Mapped[list["DeliveryHistory"]] = relationship(
        back_populates="shipment",
        cascade="all, delete-orphan",
    )
    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="shipment",
        cascade="all, delete-orphan",
    )
