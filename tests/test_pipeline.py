from src.models.predictor import GradePredictor
from src.models.trainer import ModelTrainer


def test_trainer_saves_model(tmp_path, sample_df):
    model_path = tmp_path / "model.joblib"
    trainer = ModelTrainer(model_path=model_path)
    metrics = trainer.train(sample_df)
    assert model_path.exists()
    assert "accuracy" in metrics
    assert metrics["accuracy"] >= 0


def test_predictor_returns_grade(trained_model_path):
    predictor = GradePredictor(model_path=trained_model_path)
    result = predictor.predict(
        {
            "weekly_self_study_hours": 18.0,
            "attendance_percentage": 90.0,
            "class_participation": 5.0,
        }
    )
    assert "predicted_grade" in result
    assert result["predicted_grade"] in {"A", "B", "C", "D", "F"}
