from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select, union
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.database.session import get_db
from app.models.courier_type import CourierType
from app.models.model_version import ModelVersion
from app.models.prediction import Prediction
from app.models.shipment import Shipment
from app.models.user import User


router = APIRouter(
    prefix="/analytics",
    tags=["Analytics"],
)


@router.get(
    "/overview",
    summary="Get dashboard analytics for the authenticated user",
)
def get_analytics_overview(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Return dashboard metrics based only on the current user's records."""

    user_filter = Shipment.user_id == current_user.user_id

    total_predictions = db.scalar(
        select(func.count(Prediction.prediction_id))
        .join(Shipment, Prediction.shipment_id == Shipment.shipment_id)
        .where(user_filter)
    ) or 0

    average_delivery_hours = db.scalar(
        select(func.avg(Prediction.predicted_delivery_hours))
        .join(Shipment, Prediction.shipment_id == Shipment.shipment_id)
        .where(user_filter)
    )

    active_shipments = db.scalar(
        select(func.count(Shipment.shipment_id)).where(
            user_filter,
            Shipment.shipment_status.in_(("created", "in_transit")),
        )
    ) or 0

    pickup_locations = select(
        Shipment.pickup_city.label("city")
    ).where(user_filter)

    destination_locations = select(
        Shipment.destination_city.label("city")
    ).where(user_filter)

    unique_location_query = union(
        pickup_locations,
        destination_locations,
    ).subquery()

    unique_locations = db.scalar(
        select(func.count()).select_from(unique_location_query)
    ) or 0

    dataset_rows = db.execute(
        select(
            Shipment.dataset_source,
            func.count(Prediction.prediction_id),
        )
        .join(Shipment, Prediction.shipment_id == Shipment.shipment_id)
        .where(user_filter)
        .group_by(Shipment.dataset_source)
        .order_by(Shipment.dataset_source)
    ).all()

    dataset_distribution = [
        {
            "dataset": dataset,
            "count": count,
        }
        for dataset, count in dataset_rows
    ]

    courier_rows = db.execute(
        select(
            CourierType.name,
            func.count(Prediction.prediction_id),
        )
        .join(
            Shipment,
            Prediction.shipment_id == Shipment.shipment_id,
        )
        .join(
            CourierType,
            Shipment.courier_type_id == CourierType.courier_type_id,
        )
        .where(user_filter)
        .group_by(CourierType.name)
        .order_by(CourierType.name)
    ).all()

    courier_distribution = [
        {
            "courier_type": courier_name,
            "count": count,
        }
        for courier_name, count in courier_rows
    ]

    recent_rows = db.execute(
        select(
            Prediction,
            Shipment,
            CourierType,
            ModelVersion,
        )
        .join(
            Shipment,
            Prediction.shipment_id == Shipment.shipment_id,
        )
        .join(
            CourierType,
            Shipment.courier_type_id == CourierType.courier_type_id,
        )
        .join(
            ModelVersion,
            Prediction.model_version_id == ModelVersion.model_version_id,
        )
        .where(user_filter)
        .order_by(
            Prediction.created_at.desc(),
            Prediction.prediction_id.desc(),
        )
        .limit(5)
    ).all()

    recent_predictions = [
        {
            "prediction_id": prediction.prediction_id,
            "shipment_id": shipment.shipment_id,
            "dataset": shipment.dataset_source,
            "courier_type": courier_type.name,
            "pickup_city": shipment.pickup_city,
            "destination_city": shipment.destination_city,
            "predicted_delivery_hours": float(
                prediction.predicted_delivery_hours
            ),
            "expected_delivery_datetime": (
                prediction.expected_delivery_datetime.isoformat()
            ),
            "created_at": prediction.created_at.isoformat(),
            "model_version": model_version.version_name,
        }
        for (
            prediction,
            shipment,
            courier_type,
            model_version,
        ) in recent_rows
    ]

    return {
        "total_predictions": total_predictions,
        "average_delivery_hours": (
            round(float(average_delivery_hours), 2)
            if average_delivery_hours is not None
            else None
        ),
        "active_shipments": active_shipments,
        "unique_locations": unique_locations,
        "dataset_distribution": dataset_distribution,
        "courier_distribution": courier_distribution,
        "recent_predictions": recent_predictions,
    }
