"""Tests of the API contract: what clients send and what they get back."""

from model import WINDOW_LENGTH

VALID_WINDOW = [0.1 * day for day in range(WINDOW_LENGTH)]  # 60 numbers


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_a_probability(client):
    response = client.post("/predict", json={"displacements": VALID_WINDOW})
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["event_probability"] <= 1.0
    # event_detected must agree with the 0.5 threshold
    assert body["event_detected"] == (body["event_probability"] > 0.5)


def test_predict_rejects_wrong_length(client):
    response = client.post("/predict", json={"displacements": [1.0] * 10})
    assert response.status_code == 422  # validation error, not a crash


def test_predict_rejects_non_numbers(client):
    response = client.post("/predict", json={"displacements": ["a"] * WINDOW_LENGTH})
    assert response.status_code == 422


def test_predict_rejects_missing_field(client):
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_is_logged_with_latency(client, caplog):
    caplog.set_level("INFO", logger="gnss-api")
    client.post("/predict", json={"displacements": VALID_WINDOW})
    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith("prediction probability=") for m in messages)
    assert any("path=/predict status=200 latency_ms=" in m for m in messages)


def test_health_is_not_logged(client, caplog):
    caplog.set_level("INFO", logger="gnss-api")
    client.get("/health")
    assert not any("path=/health" in record.getMessage() for record in caplog.records)
