from sqlalchemy import (
    BigInteger, DateTime, ForeignKey, Identity,
    Numeric, String, Text, func
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    prediction_log_id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )
    prediction_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("predictions.prediction_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    execution_time_ms: Mapped[float | None] = mapped_column(
        Numeric(12, 3), nullable=True
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    prediction: Mapped["Prediction"] = relationship(
        back_populates="prediction_logs"
    )
