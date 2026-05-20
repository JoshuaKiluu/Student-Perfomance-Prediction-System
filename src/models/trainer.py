"""Model training and persistence."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config.settings import get_settings
from src.data.loader import load_dataset
from src.data.preprocessor import build_preprocessor, prepare_features
from src.data.validation import validate_dataset
from src.utils.exceptions import ModelTrainingError
from src.utils.logger import get_logger

logger = get_logger("models.trainer")


class ModelTrainer:
    def __init__(self, model_path: Path | None = None):
        self.settings = get_settings()
        self.model_path = model_path or self.settings.model_path

    def build_pipeline(self) -> Pipeline:
        classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=self.settings.random_state,
            n_jobs=-1,
        )
        return Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )

    def train(self, df: pd.DataFrame | None = None) -> dict:
        logger.info("Starting model training")
        data = df if df is not None else load_dataset()
        validate_dataset(data)
        X, y = prepare_features(data)
        labels = sorted(y.unique().tolist())

        try:
            min_class = y.value_counts().min()
            n_classes = y.nunique()
            test_size = self.settings.test_size
            stratify = y if min_class >= 2 else None
            if stratify is not None and len(y) * test_size < n_classes:
                stratify = None
            if len(y) < 50:
                test_size = max(n_classes, int(len(y) * 0.15))
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=self.settings.random_state,
                stratify=stratify,
            )
            pipeline = self.build_pipeline()
            pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            cm = confusion_matrix(y_test, y_pred, labels=labels)
            metrics = {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
                "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
                "classification_report": classification_report(y_test, y_pred),
                "confusion_matrix": cm.tolist(),
                "labels": labels,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "classes": labels,
            }

            self.save(pipeline, metrics)
            logger.info("Training complete | accuracy=%.4f f1_macro=%.4f", metrics["accuracy"], metrics["f1_macro"])
            return metrics
        except Exception as exc:
            raise ModelTrainingError("Model training failed", details={"error": str(exc)}) from exc

    def save(self, pipeline: Pipeline, metrics: dict) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "pipeline": pipeline,
            "metrics": metrics,
            "feature_columns": self.settings.feature_columns,
            "target_column": self.settings.target_column,
        }
        joblib.dump(artifact, self.model_path)
        logger.info("Model saved to %s", self.model_path)
