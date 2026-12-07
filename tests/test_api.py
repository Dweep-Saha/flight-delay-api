from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VALID_FLIGHT = {
    "airline": "AA",
    "origin_airport": "JFK",
    "destination_airport": "LAX",
    "month": 7,
    "day_of_week": 5,
    "sched_hour": 18,
    "distance": 2475,
}


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_valid_response():
    response = client.post("/predict", json=VALID_FLIGHT)

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["delay_probability"] <= 1.0
    assert isinstance(body["predicted_delayed"], bool)


def test_predict_rejects_invalid_month():
    invalid_flight = {**VALID_FLIGHT, "month": 13}
    response = client.post("/predict", json=invalid_flight)

    assert response.status_code == 422