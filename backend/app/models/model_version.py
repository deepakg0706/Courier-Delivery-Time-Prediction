from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Identity,
    Index,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


class ModelVersion(Base):
    __tablename__ = "model_versions"

    __table_args__ = (
        UniqueConstraint(
            "dataset_source",
            "version_name",
            name="uq_model_versions_dataset_version",
        ),
        CheckConstraint(
            "dataset_source IN ('real_olist', 'synthetic_india')",
            name="ck_model_versions_dataset_source",
        ),
        CheckConstraint(
            "mae IS NULL OR mae >= 0",
            name="ck_model_versions_mae",
        ),
        CheckConstraint(
            "rmse IS NULL OR rmse >= 0",
            name="ck_model_versions_rmse",
        ),
        CheckConstraint(
            "r2_score IS NULL OR r2_score <= 1",
            name="ck_model_versions_r2",
        ),
        CheckConstraint(
            "target_coverage > 0 AND target_coverage <= 100",
            name="ck_model_versions_target_coverage",
        ),
        CheckConstraint(
            "conformal_quantile_hours >= 0",
            name="ck_model_versions_quantile_nonnegative",
        ),
        Index("ix_model_versions_version_name", "version_name"),
    )

    model_version_id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )

    dataset_source: Mapped[str] = mapped_column(
        String(30), nullable=False
    )
    version_name: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    algorithm: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    artifact_path: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )

    prediction_target: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    prediction_scenario: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    interval_method: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    target_coverage: Mapped[float] = mapped_column(
        Numeric(5, 2), nullable=False
    )
    conformal_quantile_hours: Mapped[float] = mapped_column(
        Numeric(16, 8), nullable=False
    )

    mae: Mapped[float | None] = mapped_column(
        Numeric(12, 4), nullable=True
    )
    rmse: Mapped[float | None] = mapped_column(
        Numeric(12, 4), nullable=True
    )
    r2_score: Mapped[float | None] = mapped_column(
        Numeric(10, 4), nullable=True
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default="false",
    )
    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="model_version"
    )
