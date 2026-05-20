"""Prediction API routes."""

from fastapi import APIRouter

from api.dependencies import predictor
from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    MetricsResponse,
    ModelInfoResponse,
    PredictionResponse,
    StudentFeatures,
)
from src.config.settings import get_settings
from src.utils.exceptions import ModelNotFoundError

router = APIRouter()


def _ensure_model():
    if predictor._artifact is None and not predictor.model_path.exists():
        raise ModelNotFoundError("Train the model first: python scripts/train.py")
    if predictor._artifact is None:
        predictor.load()


@router.post("/predict", response_model=PredictionResponse)
def predict_grade(student: StudentFeatures):
    _ensure_model()
    result = predictor.predict(student.model_dump())
    return PredictionResponse(**result)


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    _ensure_model()
    results = [PredictionResponse(**predictor.predict(s.model_dump())) for s in request.students]
    return BatchPredictionResponse(predictions=results, count=len(results))


@router.get("/metrics", response_model=MetricsResponse)
def get_metrics():
    _ensure_model()
    metrics = predictor.metrics
    return MetricsResponse(
        accuracy=metrics.get("accuracy"),
        f1_macro=metrics.get("f1_macro"),
        f1_weighted=metrics.get("f1_weighted"),
        classes=metrics.get("classes"),
        train_rows=metrics.get("train_rows"),
        confusion_matrix=metrics.get("confusion_matrix"),
        labels=metrics.get("labels"),
    )


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    _ensure_model()
    settings = get_settings()
    artifact = predictor._artifact or {}
    return ModelInfoResponse(
        model_path=str(settings.model_path),
        feature_columns=artifact.get("feature_columns", settings.feature_columns),
        target_column=artifact.get("target_column", settings.target_column),
        classes=artifact.get("metrics", {}).get("classes"),
        metrics={k: v for k, v in artifact.get("metrics", {}).items() if k != "classification_report"},
    )
