import pandas as pd
import pytest

from src.data.validation import validate_dataset
from src.utils.exceptions import DataLoadError


def test_validate_dataset_passes(sample_df):
    result = validate_dataset(sample_df)
    assert result["valid"] is True


def test_validate_dataset_fails_on_bad_grade():
    df = pd.DataFrame(
        {
            "student_id": [1],
            "weekly_self_study_hours": [10.0],
            "attendance_percentage": [90.0],
            "class_participation": [5.0],
            "total_score": [80.0],
            "grade": ["Z"],
        }
    )
    with pytest.raises(DataLoadError):
        validate_dataset(df)
