"""Model inference."""

from pathlib import Path

import joblib
import pandas as pd

from src.config.settings import get_settings
from src.utils.exceptions import ModelNotFoundError, PredictionError
from src.utils.logger import get_logger

logger = get_logger("models.predictor")


class GradePredictor:
    def __init__(self, model_path: Path | None = None):
        self.settings = get_settings()
        self.model_path = model_path or self.settings.model_path
        self._artifact: dict | None = None

    def load(self) -> None:
        if not self.model_path.exists():
            raise ModelNotFoundError(f"Model artifact not found: {self.model_path}")
        self._artifact = joblib.load(self.model_path)
        logger.info("Model loaded from %s", self.model_path)

    @property
    def pipeline(self):
        if self._artifact is None:
            self.load()
        return self._artifact["pipeline"]

    @property
    def metrics(self) -> dict:
        if self._artifact is None:
            self.load()
        return self._artifact.get("metrics", {})

    def predict(self, features: dict | pd.DataFrame) -> dict:
        try:
            if isinstance(features, dict):
                row = pd.DataFrame([features])
            else:
                row = features.copy()

            expected = self._artifact["feature_columns"] if self._artifact else self.settings.feature_columns
            row = row[expected]
            prediction = self.pipeline.predict(row)[0]
            probabilities = None
            if hasattr(self.pipeline, "predict_proba"):
                proba = self.pipeline.predict_proba(row)[0]
                classes = self.pipeline.classes_
                probabilities = {cls: float(p) for cls, p in zip(classes, proba)}

            return {
                "predicted_grade": str(prediction),
                "probabilities": probabilities,
            }
        except Exception as exc:
            raise PredictionError("Prediction failed", details={"error": str(exc)}) from exc
