"""Model evaluation utilities (CRISP-DM Phase 5)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import cross_val_score

from src.config.settings import get_settings
from src.data.loader import load_dataset
from src.data.preprocessor import prepare_features
from src.utils.logger import get_logger

logger = get_logger("models.evaluator")


class ModelEvaluator:
    def __init__(self, model_path: Path | None = None):
        self.settings = get_settings()
        self.model_path = model_path or self.settings.model_path
        self.reports_dir = Path(__file__).resolve().parents[2] / "reports"

    def load_artifact(self) -> dict:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        return joblib.load(self.model_path)

    def evaluate(self, sample_size: int = 20_000, cv_folds: int = 3) -> dict:
        artifact = self.load_artifact()
        pipeline = artifact["pipeline"]
        df = load_dataset(sample_size=sample_size)
        X, y = prepare_features(df)

        y_pred = pipeline.predict(X)
        precision, recall, f1, support = precision_recall_fscore_support(
            y, y_pred, average=None, labels=sorted(y.unique())
        )
        labels = sorted(y.unique())

        cv_scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=min(cv_folds, 3),
            scoring="f1_macro",
            n_jobs=-1,
        )

        metrics = {
            "accuracy": float(accuracy_score(y, y_pred)),
            "f1_macro": float(f1_score(y, y_pred, average="macro")),
            "f1_weighted": float(f1_score(y, y_pred, average="weighted")),
            "cv_f1_macro_mean": float(cv_scores.mean()),
            "cv_f1_macro_std": float(cv_scores.std()),
            "per_class": {
                lbl: {
                    "precision": float(p),
                    "recall": float(r),
                    "f1": float(f),
                    "support": int(s),
                }
                for lbl, p, r, f, s in zip(labels, precision, recall, f1, support)
            },
            "classification_report": classification_report(y, y_pred),
            "confusion_matrix": confusion_matrix(y, y_pred, labels=labels).tolist(),
            "labels": labels,
            "rows_evaluated": len(y),
        }
        return metrics

    def save_confusion_matrix_plot(self, metrics: dict) -> Path:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        labels = metrics["labels"]
        cm = np.array(metrics["confusion_matrix"])

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix — Grade Classifier")

        out_path = self.reports_dir / "confusion_matrix.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix saved to %s", out_path)
        return out_path

    def save_report(self, metrics: dict) -> Path:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.reports_dir / "evaluation.json"
        export = {k: v for k, v in metrics.items() if k != "classification_report"}
        json_path.write_text(json.dumps(export, indent=2), encoding="utf-8")

        md_path = self.reports_dir / "evaluation_report.md"
        md = [
            "# Model Evaluation Report\n",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Accuracy | {metrics['accuracy']:.4f} |",
            f"| F1 (macro) | {metrics['f1_macro']:.4f} |",
            f"| F1 (weighted) | {metrics['f1_weighted']:.4f} |",
            f"| CV F1 macro (mean ± std) | {metrics['cv_f1_macro_mean']:.4f} ± {metrics['cv_f1_macro_std']:.4f} |",
            f"| Rows evaluated | {metrics['rows_evaluated']:,} |\n",
            "## Per-Class Metrics\n",
            "| Grade | Precision | Recall | F1 | Support |",
            "|-------|-----------|--------|-----|---------|",
        ]
        for grade, vals in metrics["per_class"].items():
            md.append(
                f"| {grade} | {vals['precision']:.3f} | {vals['recall']:.3f} | {vals['f1']:.3f} | {vals['support']:,} |"
            )
        md.extend(["\n## Classification Report\n", "```", metrics["classification_report"], "```"])
        md_path.write_text("\n".join(md), encoding="utf-8")
        return self.reports_dir
