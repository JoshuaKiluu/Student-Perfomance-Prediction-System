from fastapi.testclient import TestClient

from api.dependencies import predictor
from api.main import app


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "app_name" in data


def test_predict_endpoint(trained_model_path, monkeypatch):
    predictor.model_path = trained_model_path
    predictor._artifact = None
    predictor.load()

    client = TestClient(app)
    payload = {
        "weekly_self_study_hours": 18.0,
        "attendance_percentage": 90.0,
        "class_participation": 5.0,
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    assert "predicted_grade" in response.json()
