"""
data_processor.py
-----------------
Handles loading, cleaning, and preprocessing of student performance data.
Applies core concepts from SMA390: data types, NumPy arrays, Pandas DataFrames.
"""

import pandas as pd
import numpy as np


def load_data(filepath: str, sample_size: int = 10000) -> pd.DataFrame:
    """
    Load student performance CSV and take a reproducible sample for speed.
    Returns a cleaned DataFrame.
    """
    df = pd.read_csv(filepath)
    # Sample for manageability while keeping statistical representativeness
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove nulls and out-of-range values. Applies error-checking concepts
    from the lecture (conditional statements, error analysis).
    """
    df = df.dropna()
    # Enforce realistic value ranges
    df = df[df["attendance_percentage"].between(0, 100)]
    df = df[df["total_score"].between(0, 100)]
    df = df[df["weekly_self_study_hours"] >= 0]
    df = df[df["class_participation"].between(0, 10)]
    return df.reset_index(drop=True)


def get_feature_matrix(df: pd.DataFrame):
    """
    Extract feature matrix X and target vector y as NumPy arrays.
    Demonstrates Vectors and Matrices concepts from Section 2.1 of lecture notes.
    """
    feature_cols = ["weekly_self_study_hours", "attendance_percentage", "class_participation"]
    X = df[feature_cols].values          # NumPy 2D array (matrix)
    y_score = df["total_score"].values   # NumPy 1D array (vector)
    y_grade = df["grade"].values         # Categorical target
    return X, y_score, y_grade, feature_cols


def descriptive_stats(df: pd.DataFrame) -> dict:
    """
    Compute key descriptive statistics. Returns a plain dict for easy rendering.
    Uses NumPy statistical functions (mean, std, min, max, median).
    """
    numeric = ["weekly_self_study_hours", "attendance_percentage",
               "class_participation", "total_score"]
    stats = {}
    for col in numeric:
        arr = df[col].values
        stats[col] = {
            "mean":   float(np.mean(arr)),
            "std":    float(np.std(arr)),
            "min":    float(np.min(arr)),
            "max":    float(np.max(arr)),
            "median": float(np.median(arr)),
        }
    return stats


def grade_distribution(df: pd.DataFrame) -> dict:
    """Return grade counts as a dict, sorted A→F."""
    counts = df["grade"].value_counts().to_dict()
    order = ["A", "B", "C", "D", "F"]
    return {g: counts.get(g, 0) for g in order if g in counts}
