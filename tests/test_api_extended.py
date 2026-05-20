from fastapi.testclient import TestClient

from api.dependencies import predictor
from api.main import app


def test_batch_predict(trained_model_path):
    predictor.model_path = trained_model_path
    predictor._artifact = None
    predictor.load()

    client = TestClient(app)
    payload = {
        "students": [
            {"weekly_self_study_hours": 18.0, "attendance_percentage": 90.0, "class_participation": 5.0},
            {"weekly_self_study_hours": 5.0, "attendance_percentage": 60.0, "class_participation": 2.0},
        ]
    }
    response = client.post("/api/v1/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2


def test_model_info(trained_model_path):
    predictor.model_path = trained_model_path
    predictor._artifact = None
    predictor.load()

    client = TestClient(app)
    response = client.get("/api/v1/model/info")
    assert response.status_code == 200
    assert "feature_columns" in response.json()
