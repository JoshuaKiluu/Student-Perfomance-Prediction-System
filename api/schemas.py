"""Pydantic request/response schemas."""

from typing import Dict, Optional

from pydantic import BaseModel, Field


class StudentFeatures(BaseModel):
    weekly_self_study_hours: float = Field(..., ge=0, le=60, description="Hours per week")
    attendance_percentage: float = Field(..., ge=0, le=100, description="Attendance %")
    class_participation: float = Field(..., ge=0, le=10, description="Participation score (0-10)")


class PredictionResponse(BaseModel):
    predicted_grade: str
    probabilities: Optional[Dict[str, float]] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    app_name: str
    version: str


class MetricsResponse(BaseModel):
    accuracy: Optional[float] = None
    f1_macro: Optional[float] = None
    f1_weighted: Optional[float] = None
    classes: Optional[list] = None
    train_rows: Optional[int] = None
    confusion_matrix: Optional[list] = None
    labels: Optional[list] = None


class ModelInfoResponse(BaseModel):
    model_path: str
    feature_columns: list
    target_column: str
    classes: Optional[list] = None
    metrics: Optional[dict] = None


class BatchPredictionRequest(BaseModel):
    students: list[StudentFeatures] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int
