"""Data quality validation (CRISP-DM Phase 3)."""

import pandas as pd

from src.config.settings import get_settings
from src.utils.exceptions import DataLoadError
from src.utils.logger import get_logger

logger = get_logger("data.validation")

VALID_GRADES = {"A", "B", "C", "D", "F"}


def validate_dataset(df: pd.DataFrame) -> dict:
    settings = get_settings()
    errors = []

    required = set(settings.feature_columns + [settings.target_column, "student_id"])
    missing_cols = required - set(df.columns)
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")

    if settings.target_column in df.columns:
        invalid_grades = set(df[settings.target_column].astype(str).unique()) - VALID_GRADES
        if invalid_grades:
            errors.append(f"Invalid grades: {invalid_grades}")

    for col in settings.feature_columns:
        if col in df.columns:
            if df[col].isnull().any():
                errors.append(f"Null values in {col}: {int(df[col].isnull().sum())}")
            if col == "attendance_percentage" and ((df[col] < 0) | (df[col] > 100)).any():
                errors.append(f"{col} out of range [0, 100]")
            if col == "class_participation" and ((df[col] < 0) | (df[col] > 10)).any():
                errors.append(f"{col} out of range [0, 10]")

    if errors:
        raise DataLoadError("Dataset validation failed", details={"errors": errors})

    result = {
        "valid": True,
        "rows": len(df),
        "columns": list(df.columns),
        "grade_classes": sorted(df[settings.target_column].astype(str).unique().tolist()),
    }
    logger.info("Dataset validation passed | rows=%d", len(df))
    return result
