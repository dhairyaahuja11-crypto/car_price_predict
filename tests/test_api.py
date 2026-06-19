"""API contract tests (model mocked out)."""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    mock_loader = MagicMock()
    mock_loader.model = MagicMock()
    mock_loader.model_version = "1"
    mock_loader.run_id = "abc123"
    mock_loader.predict.return_value = 550000.0

    with patch("api.main.get_loader", return_value=mock_loader):
        from api.main import app
        with TestClient(app) as c:
            yield c


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_valid(client):
    payload = {
        "Car_Name": "maruti swift",
        "year": 2018,
        "km_driven": 45000,
        "fuel": "Petrol",
        "seller_type": "Individual",
        "transmission": "Manual",
        "owner": "First Owner",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_price_inr"] == 550000.0
    assert data["model_version"] == "1"


def test_predict_invalid_fuel(client):
    payload = {
        "Car_Name": "x",
        "year": 2018,
        "km_driven": 10000,
        "fuel": "Coal",  # invalid
        "seller_type": "Individual",
        "transmission": "Manual",
        "owner": "First Owner",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_metrics_endpoint(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert b"predict_requests_total" in resp.content
