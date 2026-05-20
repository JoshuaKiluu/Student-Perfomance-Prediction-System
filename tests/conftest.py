"""Pytest fixtures."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Balanced mini-dataset (≥2 per grade) for stratified split in tests."""
    rows = []
    grades = ["A", "B", "C", "D", "F"]
    for i, grade in enumerate(grades):
        for j in range(10):
            rows.append(
                {
                    "student_id": i * 10 + j,
                    "weekly_self_study_hours": min(40.0, max(0.0, 20.0 - i * 3 + j * 0.5)),
                    "attendance_percentage": min(100.0, max(0.0, 90.0 - i * 8 + j * 0.5)),
                    "class_participation": min(10.0, max(0.0, 8.0 - i * 1.2)),
                    "total_score": min(100.0, max(0.0, 95.0 - i * 10)),
                    "grade": grade,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def trained_model_path(tmp_path, sample_df):
    from src.models.trainer import ModelTrainer

    model_path = tmp_path / "test_model.joblib"
    trainer = ModelTrainer(model_path=model_path)
    trainer.train(sample_df)
    return model_path
