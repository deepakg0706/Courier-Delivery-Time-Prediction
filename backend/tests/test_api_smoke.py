from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["application"] == "Courier Delivery Time Prediction"


def test_required_api_routes_are_registered():
    response = client.get("/openapi.json")

    assert response.status_code == 200
    paths = response.json()["paths"]

    required_routes = [
        "/api/v1/health",
        "/api/v1/auth/register",
        "/api/v1/auth/login",
        "/api/v1/auth/me",
        "/api/v1/predictions/courier-types",
        "/api/v1/predictions/estimate",
        "/api/v1/predictions/history",
        "/api/v1/analytics/overview",
    ]

    for route in required_routes:
        assert route in paths, f"Missing API route: {route}"


def test_prediction_history_detail_route_is_registered():
    response = client.get("/openapi.json")

    assert response.status_code == 200
    paths = response.json()["paths"]

    assert "/api/v1/predictions/history/{prediction_id}" in paths


def test_api_documentation_is_available():
    response = client.get("/docs")

    assert response.status_code == 200
    assert "swagger" in response.text.lower()
