"""
model_trainer.py
----------------
Trains, evaluates, and exposes prediction functions for:
  1. Score regression  (Linear Regression, Ridge)
  2. Grade classification (Random Forest, Logistic Regression)

Applies course concepts:
  - NumPy arrays / matrix operations (Section 2.1)
  - Numerical methods & optimization (Section 3.3)
  - Sub-routine libraries: scikit-learn (Section 3 of Lecture 4)
  - Error analysis via metrics (Section 3.4)
  - Functions / modularity (Lecture 4)
"""

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix
)
import os
import pickle


# ─────────────────────────────────────────────
#  Helper utilities
# ─────────────────────────────────────────────

def _split(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def _scale(X_train, X_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    return X_train_s, X_test_s, scaler


# ─────────────────────────────────────────────
#  Score Regression
# ─────────────────────────────────────────────

def train_regression(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Train Linear Regression and Ridge Regression models to predict total_score.
    Returns a bundle with both models, scaler, metrics, and test data.
    """
    X_train, X_test, y_train, y_test = _split(X, y)
    X_train_s, X_test_s, scaler = _scale(X_train, X_test)

    # Linear Regression (core numerical method from lecture)
    lr = LinearRegression()
    lr.fit(X_train_s, y_train)
    y_pred_lr = lr.predict(X_test_s)

    # Ridge (regularised variant)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_s, y_train)
    y_pred_ridge = ridge.predict(X_test_s)

    # Error analysis — RMSE, R²
    metrics = {
        "linear_regression": {
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred_lr))),
            "r2":   float(r2_score(y_test, y_pred_lr)),
            "mae":  float(np.mean(np.abs(y_test - y_pred_lr))),
        },
        "ridge_regression": {
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred_ridge))),
            "r2":   float(r2_score(y_test, y_pred_ridge)),
            "mae":  float(np.mean(np.abs(y_test - y_pred_ridge))),
        }
    }

    # Cross-validation (5-fold)
    cv_scores = cross_val_score(lr, X_train_s, y_train, cv=5, scoring="r2")
    metrics["linear_regression"]["cv_r2_mean"] = float(np.mean(cv_scores))
    metrics["linear_regression"]["cv_r2_std"]  = float(np.std(cv_scores))

    return {
        "best_model": lr,           # primary model for predictions
        "ridge_model": ridge,
        "scaler": scaler,
        "metrics": metrics,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred_lr,
        "coefficients": lr.coef_.tolist(),
        "intercept": float(lr.intercept_),
    }


# ─────────────────────────────────────────────
#  Grade Classification
# ─────────────────────────────────────────────

def train_classifier(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Train Random Forest and Logistic Regression classifiers to predict grade.
    Returns a bundle with models, scaler, label encoder, and metrics.
    """
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = _split(X, y_enc)
    X_train_s, X_test_s, scaler = _scale(X_train, X_test)

    # Random Forest Classifier
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train_s, y_train)
    y_pred_rf = rf.predict(X_test_s)

    # Logistic Regression
    logreg = LogisticRegression(max_iter=500, random_state=42)
    logreg.fit(X_train_s, y_train)
    y_pred_lr = logreg.predict(X_test_s)

    metrics = {
        "random_forest": {
            "accuracy":  float(accuracy_score(y_test, y_pred_rf)),
            "report":    classification_report(y_test, y_pred_rf,
                             target_names=le.classes_, output_dict=True),
            "confusion": confusion_matrix(y_test, y_pred_rf).tolist(),
        },
        "logistic_regression": {
            "accuracy":  float(accuracy_score(y_test, y_pred_lr)),
            "report":    classification_report(y_test, y_pred_lr,
                             target_names=le.classes_, output_dict=True),
            "confusion": confusion_matrix(y_test, y_pred_lr).tolist(),
        }
    }

    # Feature importance from Random Forest
    feature_importances = rf.feature_importances_.tolist()

    return {
        "best_model": rf,
        "logreg_model": logreg,
        "scaler": scaler,
        "label_encoder": le,
        "metrics": metrics,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred_rf,
        "feature_importances": feature_importances,
    }


# ─────────────────────────────────────────────
#  Prediction interface
# ─────────────────────────────────────────────

def predict_student(
    study_hours: float,
    attendance: float,
    participation: float,
    reg_bundle: dict,
    clf_bundle: dict,
) -> dict:
    """
    Given raw student inputs, return predicted score and grade.
    Demonstrates functions and sub-routine reuse (Lecture 4).
    """
    X_input = np.array([[study_hours, attendance, participation]])

    # Score prediction
    X_scaled_reg = reg_bundle["scaler"].transform(X_input)
    predicted_score = float(reg_bundle["best_model"].predict(X_scaled_reg)[0])
    predicted_score = float(np.clip(predicted_score, 0, 100))  # clamp to valid range

    # Grade prediction
    X_scaled_clf = clf_bundle["scaler"].transform(X_input)
    grade_enc = clf_bundle["best_model"].predict(X_scaled_clf)[0]
    grade_proba = clf_bundle["best_model"].predict_proba(X_scaled_clf)[0]
    le = clf_bundle["label_encoder"]
    predicted_grade = le.inverse_transform([grade_enc])[0]
    grade_probabilities = {le.inverse_transform([i])[0]: float(p)
                           for i, p in enumerate(grade_proba)}

    return {
        "predicted_score": predicted_score,
        "predicted_grade": predicted_grade,
        "grade_probabilities": grade_probabilities,
    }


# ─────────────────────────────────────────────
#  Persistence
# ─────────────────────────────────────────────

def save_models(reg_bundle: dict, clf_bundle: dict, out_dir: str = "models") -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "regression_bundle.pkl"), "wb") as f:
        pickle.dump(reg_bundle, f)
    with open(os.path.join(out_dir, "classifier_bundle.pkl"), "wb") as f:
        pickle.dump(clf_bundle, f)


def load_models(out_dir: str = "models") -> tuple:
    with open(os.path.join(out_dir, "regression_bundle.pkl"), "rb") as f:
        reg_bundle = pickle.load(f)
    with open(os.path.join(out_dir, "classifier_bundle.pkl"), "rb") as f:
        clf_bundle = pickle.load(f)
    return reg_bundle, clf_bundle
