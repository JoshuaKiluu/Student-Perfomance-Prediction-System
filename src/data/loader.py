"""Dataset loading utilities."""

from pathlib import Path

import pandas as pd

from src.config.settings import get_settings
from src.utils.exceptions import DataLoadError
from src.utils.logger import get_logger

logger = get_logger("data.loader")


def load_dataset(
    path: Path | None = None,
    *,
    sample_size: int | None = None,
    random_state: int | None = None,
) -> pd.DataFrame:
    settings = get_settings()
    data_path = path or settings.data_path
    sample = sample_size if sample_size is not None else settings.train_sample_size
    seed = random_state if random_state is not None else settings.random_state

    logger.info("Loading dataset from %s", data_path)

    if not data_path.exists():
        raise DataLoadError(f"Dataset not found: {data_path}")

    try:
        df = pd.read_csv(data_path)
    except Exception as exc:
        raise DataLoadError(f"Failed to read CSV: {data_path}", details={"error": str(exc)}) from exc

    if sample and len(df) > sample:
        df = df.sample(n=sample, random_state=seed).reset_index(drop=True)
        logger.info("Sampled %d rows for training", sample)
    else:
        logger.info("Loaded full dataset (%d rows)", len(df))

    required = set(settings.feature_columns + [settings.target_column])
    missing = required - set(df.columns)
    if missing:
        raise DataLoadError("Dataset missing required columns", details={"missing": list(missing)})

    return df
