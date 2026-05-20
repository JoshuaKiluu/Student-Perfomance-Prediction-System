#!/usr/bin/env python
"""Evaluate trained model and export reports (CRISP-DM Phase 5)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.evaluator import ModelEvaluator  # noqa: E402
from src.utils.logger import setup_logging  # noqa: E402


def main() -> int:
    setup_logging()
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate()
    evaluator.save_report(metrics)
    evaluator.save_confusion_matrix_plot(metrics)
    print(f"Evaluation | accuracy={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
