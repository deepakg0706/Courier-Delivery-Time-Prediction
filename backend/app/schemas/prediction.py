from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


DatasetSource = Literal["real_olist", "synthetic_india"]


class PredictionRequest(BaseModel):
    """Raw shipment information submitted by an authenticated customer."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        str_strip_whitespace=True,
    )

    dataset: DatasetSource
    courier_type_id: int = Field(gt=0, strict=True)

    pickup_city: str = Field(min_length=1, max_length=120)
    destination_city: str = Field(min_length=1, max_length=120)
    pickup_state: str = Field(min_length=1, max_length=120)
    destination_state: str = Field(min_length=1, max_length=120)

    item_count: int = Field(gt=0, strict=True)

    package_weight_kg: float | None = Field(default=None, ge=0)
    package_volume_cm3: float | None = Field(default=None, gt=0)
    purchase_to_carrier_hours: float | None = Field(default=None, ge=0)
    distance_km: float | None = Field(default=None, ge=0)

    pickup_datetime: datetime

    @field_validator(
        "pickup_city",
        "destination_city",
        "pickup_state",
        "destination_state",
    )
    @classmethod
    def validate_nonempty_location(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Location fields cannot be empty.")
        return value.strip()

    @field_validator("pickup_datetime")
    @classmethod
    def validate_timezone_aware_datetime(
        cls,
        value: datetime,
    ) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "pickup_datetime must include a timezone offset."
            )
        return value


class PredictionResponse(BaseModel):
    """Result of a successfully saved delivery prediction."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    prediction_id: int
    shipment_id: int
    dataset: DatasetSource
    model_version: str

    predicted_delivery_hours: float
    lower_interval_hours: float
    upper_interval_hours: float
    expected_delivery_datetime: datetime

    # Fraction: 0.90 means nominal 90% target coverage.
    interval_coverage: float = Field(gt=0, le=1)

    interval_method: str
    prediction_target: str
    prediction_scenario: str
    limitations: list[str]


class PredictionHistoryItem(BaseModel):
    """A saved prediction with its shipment summary."""

    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
    )

    prediction_id: int
    shipment_id: int
    dataset: DatasetSource
    courier_type: str

    pickup_city: str
    destination_city: str
    pickup_state: str
    destination_state: str

    pickup_datetime: datetime

    predicted_delivery_hours: float
    lower_interval_hours: float
    upper_interval_hours: float
    expected_delivery_datetime: datetime
    interval_coverage: float

    model_version: str
    created_at: datetime


class PredictionHistoryResponse(BaseModel):
    """Paginated customer prediction history."""

    items: list[PredictionHistoryItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class CourierTypeResponse(BaseModel):
    courier_type_id: int
    name: str
    description: str | None = None
