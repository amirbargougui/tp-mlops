
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "prediction_count" in response.json()


def test_predict():
    response = client.post(
        "/predict",
        params={"hours_studied": 5, "sleep_hours": 8}
    )
    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]


def test_predict_high_values():
    response = client.post(
        "/predict",
        params={"hours_studied": 15, "sleep_hours": 8}
    )
    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]


def test_predict_negative_hours():
    response = client.post(
        "/predict",
        params={"hours_studied": -5, "sleep_hours": 8}
    )
    assert response.status_code == 422


def test_predict_negative_sleep():
    response = client.post(
        "/predict",
        params={"hours_studied": 5, "sleep_hours": -2}
    )
    assert response.status_code == 422


def test_predict_missing_hours():
    response = client.post(
        "/predict",
        params={"sleep_hours": 8}
    )
    assert response.status_code == 422


def test_predict_missing_sleep():
    response = client.post(
        "/predict",
        params={"hours_studied": 5}
    )
    assert response.status_code == 422
