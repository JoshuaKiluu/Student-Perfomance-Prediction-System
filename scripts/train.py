#!/usr/bin/env python
"""Train the grade classification model."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.train_pipeline import run_training_pipeline  # noqa: E402


def main() -> int:
    metrics = run_training_pipeline(evaluate=False)
    from src.models.evaluator import ModelEvaluator  # noqa: WPS433

    evaluator = ModelEvaluator()
    eval_metrics = evaluator.evaluate()
    evaluator.save_report(eval_metrics)
    evaluator.save_confusion_matrix_plot(eval_metrics)
    metrics["evaluation"] = {
        "accuracy": eval_metrics["accuracy"],
        "f1_macro": eval_metrics["f1_macro"],
        "cv_f1_macro_mean": eval_metrics["cv_f1_macro_mean"],
    }
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))
    print("\n--- Classification Report ---\n")
    print(metrics["classification_report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
