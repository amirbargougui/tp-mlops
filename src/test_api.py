from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_predict():
    response = client.post(
        "/predict",
        params={"hours_studied": 5, "sleep_hours": 8}
    )
    assert response.status_code == 200
    assert "prediction" in response.json()
