from sqlalchemy import (
    BigInteger, CheckConstraint, DateTime, ForeignKey,
    Identity, Numeric, String, func
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


class DeliveryHistory(Base):
    __tablename__ = "delivery_history"

    __table_args__ = (
        CheckConstraint(
            "actual_delivery_hours >= 0",
            name="ck_delivery_history_hours_nonnegative",
        ),
    )

    delivery_history_id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )
    shipment_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("shipments.shipment_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    actual_delivery_datetime: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    actual_delivery_hours: Mapped[float] = mapped_column(
        Numeric(10, 2), nullable=False
    )
    delivery_status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="delivered",
        server_default="delivered"
    )
    recorded_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    shipment: Mapped["Shipment"] = relationship(
        back_populates="delivery_history"
    )
