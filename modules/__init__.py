# modules/__init__.py
from .data_processor import load_data, clean_data, get_feature_matrix, descriptive_stats, grade_distribution
from .model_trainer   import train_regression, train_classifier, predict_student, save_models, load_models
from .visualizer      import generate_all
