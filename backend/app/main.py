from datetime import date, datetime, timezone
import math

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.predictions import router as predictions_router
from app.api.v1.auth import router as auth_router
from app.api.v1.analytics import router as analytics_router


def make_json_safe(value):
    """Make validation error details safe for JSON serialization."""

    if isinstance(value, float):
        if not math.isfinite(value):
            return repr(value)
        return value

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, (str, int, bool)) or value is None:
        return value

    return str(value)


app = FastAPI(
    title="Courier Delivery Time Prediction API",
    description=(
        "Backend API for predicting courier delivery duration "
        "and expected delivery dates."
    ),
    version="1.0.0",
)

# Allow the local Vite development frontend to access the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    return JSONResponse(
        status_code=422,
        content={
            "detail": make_json_safe(exc.errors())
        },
    )


api_router = APIRouter()


@api_router.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "application": "Courier Delivery Time Prediction",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


app.include_router(api_router, prefix="/api/v1")
app.include_router(predictions_router, prefix="/api/v1")
app.include_router(auth_router, prefix="/api/v1")
app.include_router(analytics_router, prefix="/api/v1")


@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Welcome to Courier Delivery Time Prediction API",
        "version": app.version,
        "docs": "/docs",
        "health": "/api/v1/health",
        "prediction": "/api/v1/predictions/estimate",
    }
