from __future__ import annotations

import math
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.database.session import get_db
from app.models.courier_type import CourierType
from app.models.model_version import ModelVersion
from app.models.prediction import Prediction
from app.models.prediction_log import PredictionLog
from app.models.shipment import Shipment
from app.models.user import User
from app.schemas.prediction import (
    CourierTypeResponse,
    PredictionHistoryItem,
    PredictionHistoryResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.services.prediction_service import (
    engineer_pickup_time_features,
    predict_delivery,
)


router = APIRouter(
    prefix="/predictions",
    tags=["Predictions"],
)


def _build_history_item(
    prediction: Prediction,
    shipment: Shipment,
    courier_type: CourierType,
    model_version: ModelVersion,
) -> PredictionHistoryItem:
    """Convert joined database records into the public history schema."""

    return PredictionHistoryItem(
        prediction_id=prediction.prediction_id,
        shipment_id=shipment.shipment_id,
        dataset=shipment.dataset_source,
        courier_type=courier_type.name,
        pickup_city=shipment.pickup_city,
        destination_city=shipment.destination_city,
        pickup_state=shipment.pickup_state,
        destination_state=shipment.destination_state,
        pickup_datetime=shipment.pickup_datetime,
        predicted_delivery_hours=float(
            prediction.predicted_delivery_hours
        ),
        lower_interval_hours=float(prediction.lower_interval_hours),
        upper_interval_hours=float(prediction.upper_interval_hours),
        expected_delivery_datetime=prediction.expected_delivery_datetime,
        # Database stores percentage; API returns a fraction.
        interval_coverage=float(prediction.interval_coverage) / 100.0,
        model_version=model_version.version_name,
        created_at=prediction.created_at,
    )


@router.get(
    "/courier-types",
    response_model=list[CourierTypeResponse],
    summary="List active courier types",
)
def list_courier_types(
    db: Session = Depends(get_db),
) -> list[CourierTypeResponse]:
    """Return courier types currently available for new shipments."""

    statement = (
        select(CourierType)
        .where(CourierType.is_active.is_(True))
        .order_by(CourierType.courier_type_id.asc())
    )

    courier_types = db.scalars(statement).all()

    return [
        CourierTypeResponse(
            courier_type_id=item.courier_type_id,
            name=item.name,
            description=item.description,
        )
        for item in courier_types
    ]


@router.post(
    "/estimate",
    response_model=PredictionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a shipment and estimate its delivery duration",
    description=(
        "Requires customer authentication. Accepts raw shipment details, "
        "generates model features on the backend, runs the selected local "
        "model, and saves the shipment, prediction, and execution log "
        "together in one database transaction."
    ),
)
def estimate_delivery(
    request: PredictionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PredictionResponse:
    # Only currently active courier types may be selected.
    courier_type = db.scalar(
        select(CourierType).where(
            CourierType.courier_type_id == request.courier_type_id,
            CourierType.is_active.is_(True),
        )
    )

    if courier_type is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The selected courier type does not exist or is inactive.",
        )

    # Generate the exact four time features expected by the trained model.
    time_features = engineer_pickup_time_features(
        request.pickup_datetime
    )

    is_weekend = request.pickup_datetime.weekday() >= 5
    is_cross_state = (
        request.pickup_state.casefold()
        != request.destination_state.casefold()
    )

    # Keep these names aligned with Phase 8's training feature list.
    features: dict[str, Any] = {
        "item_count": request.item_count,
        "package_weight_kg": request.package_weight_kg,
        "package_volume_cm3": request.package_volume_cm3,
        "pickup_hour_sin": time_features["pickup_hour_sin"],
        "pickup_hour_cos": time_features["pickup_hour_cos"],
        "pickup_day_of_week_sin": (
            time_features["pickup_day_of_week_sin"]
        ),
        "pickup_day_of_week_cos": (
            time_features["pickup_day_of_week_cos"]
        ),
        "is_weekend": is_weekend,
        "is_cross_state": is_cross_state,
        "purchase_to_carrier_hours": (
            request.purchase_to_carrier_hours
        ),
    }

    started_at = time.perf_counter()

    try:
        result = predict_delivery(
            dataset=request.dataset,
            features=features,
            pickup_datetime=request.pickup_datetime,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except (FileNotFoundError, OSError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "The prediction model is currently unavailable. "
                "Please try again later."
            ),
        ) from exc

    execution_time_ms = (time.perf_counter() - started_at) * 1000.0

    try:
        # Resolve the exact registered model version for this dataset.
        model_version = db.scalar(
            select(ModelVersion).where(
                ModelVersion.dataset_source == request.dataset,
                ModelVersion.version_name == result.model_version,
                ModelVersion.is_active.is_(True),
            )
        )

        if model_version is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "The prediction model has no matching active "
                    "database registry entry."
                ),
            )

        # 1. Save the shipment.
        shipment = Shipment(
            user_id=current_user.user_id,
            courier_type_id=courier_type.courier_type_id,
            dataset_source=request.dataset,
            pickup_city=request.pickup_city,
            destination_city=request.destination_city,
            pickup_state=request.pickup_state,
            destination_state=request.destination_state,
            item_count=request.item_count,
            package_weight_kg=request.package_weight_kg,
            package_volume_cm3=request.package_volume_cm3,
            purchase_to_carrier_hours=(
                request.purchase_to_carrier_hours
            ),
            distance_km=request.distance_km,
            pickup_datetime=request.pickup_datetime,
        )

        db.add(shipment)
        db.flush()

        # Store JSON-safe values. Missing optional features remain None,
        # rather than being stored as NaN.
        feature_snapshot = {
            name: (
                float(value)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else value
            )
            for name, value in features.items()
        }

        # 2. Save the prediction. The database stores coverage as percent.
        prediction = Prediction(
            shipment_id=shipment.shipment_id,
            model_version_id=model_version.model_version_id,
            feature_snapshot=feature_snapshot,
            predicted_delivery_hours=result.predicted_delivery_hours,
            expected_delivery_datetime=(
                result.expected_delivery_datetime
            ),
            lower_interval_hours=result.lower_interval_hours,
            upper_interval_hours=result.upper_interval_hours,
            interval_coverage=result.interval_coverage * 100.0,
        )

        db.add(prediction)
        db.flush()

        # 3. Save a successful execution log.
        prediction_log = PredictionLog(
            prediction_id=prediction.prediction_id,
            status="success",
            execution_time_ms=execution_time_ms,
            error_message=None,
        )

        db.add(prediction_log)

        # Shipment, prediction, and log are committed atomically.
        db.commit()

        return PredictionResponse(
            prediction_id=prediction.prediction_id,
            shipment_id=shipment.shipment_id,
            dataset=result.dataset,
            model_version=result.model_version,
            predicted_delivery_hours=result.predicted_delivery_hours,
            lower_interval_hours=result.lower_interval_hours,
            upper_interval_hours=result.upper_interval_hours,
            expected_delivery_datetime=(
                result.expected_delivery_datetime
            ),
            interval_coverage=result.interval_coverage,
            interval_method=result.interval_method,
            prediction_target=result.prediction_target,
            prediction_scenario=result.prediction_scenario,
            limitations=list(result.limitations),
        )

    except HTTPException:
        db.rollback()
        raise

    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "The shipment or prediction could not be saved because "
                "of a database constraint conflict."
            ),
        ) from exc

    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "The database is temporarily unable to save this "
                "prediction. Please try again."
            ),
        ) from exc

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while saving the prediction.",
        ) from exc


@router.get(
    "/history",
    response_model=PredictionHistoryResponse,
    summary="Get the authenticated customer's prediction history",
)
def get_prediction_history(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PredictionHistoryResponse:
    """Return only predictions belonging to the authenticated user."""

    ownership_filter = Shipment.user_id == current_user.user_id

    count_statement = (
        select(func.count(Prediction.prediction_id))
        .join(
            Shipment,
            Prediction.shipment_id == Shipment.shipment_id,
        )
        .where(ownership_filter)
    )

    total = db.scalar(count_statement) or 0
    total_pages = math.ceil(total / page_size) if total else 0

    statement = (
        select(Prediction, Shipment, CourierType, ModelVersion)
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
            Prediction.model_version_id
            == ModelVersion.model_version_id,
        )
        .where(ownership_filter)
        .order_by(Prediction.created_at.desc(), Prediction.prediction_id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )

    rows = db.execute(statement).all()

    items = [
        _build_history_item(
            prediction=prediction,
            shipment=shipment,
            courier_type=courier_type,
            model_version=model_version,
        )
        for prediction, shipment, courier_type, model_version in rows
    ]

    return PredictionHistoryResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get(
    "/history/{prediction_id}",
    response_model=PredictionHistoryItem,
    summary="Get one saved prediction",
)
def get_prediction_history_item(
    prediction_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PredictionHistoryItem:
    """Allow customers to view their own prediction; admins may view any."""

    statement = (
        select(Prediction, Shipment, CourierType, ModelVersion)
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
            Prediction.model_version_id
            == ModelVersion.model_version_id,
        )
        .where(Prediction.prediction_id == prediction_id)
    )

    row = db.execute(statement).first()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction not found.",
        )

    prediction, shipment, courier_type, model_version = row

    if (
        shipment.user_id != current_user.user_id
        and current_user.role != "admin"
    ):
        # Do not reveal whether another customer's prediction exists.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction not found.",
        )

    return _build_history_item(
        prediction=prediction,
        shipment=shipment,
        courier_type=courier_type,
        model_version=model_version,
    )
