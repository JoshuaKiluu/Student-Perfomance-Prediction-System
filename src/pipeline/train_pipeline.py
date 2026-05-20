"""End-to-end training pipeline entrypoint."""

from src.models.evaluator import ModelEvaluator
from src.models.trainer import ModelTrainer
from src.utils.logger import setup_logging


def run_training_pipeline(*, evaluate: bool = False) -> dict:
    setup_logging()
    trainer = ModelTrainer()
    metrics = trainer.train()
    if evaluate:
        evaluator = ModelEvaluator(model_path=trainer.model_path)
        eval_metrics = evaluator.evaluate()
        evaluator.save_report(eval_metrics)
        evaluator.save_confusion_matrix_plot(eval_metrics)
        metrics["evaluation"] = {
            "f1_macro": eval_metrics["f1_macro"],
            "cv_f1_macro_mean": eval_metrics["cv_f1_macro_mean"],
        }
    return metrics
