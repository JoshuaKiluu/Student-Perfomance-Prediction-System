"""Feature preparation and sklearn preprocessing pipeline."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config.settings import get_settings


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    settings = get_settings()
    X = df[settings.feature_columns].copy()
    y = df[settings.target_column].astype(str).copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    settings = get_settings()
    numeric_features = settings.feature_columns

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[("num", numeric_pipeline, numeric_features)],
        remainder="drop",
    )
