"""Centralized logging configuration."""

import logging
import sys
from pathlib import Path

from src.config.settings import get_settings


def setup_logging(log_dir: Path | None = None, level: str | None = None) -> logging.Logger:
    settings = get_settings()
    log_directory = log_dir or settings.log_dir
    log_directory.mkdir(parents=True, exist_ok=True)

    log_level = getattr(logging, (level or settings.log_level).upper(), logging.INFO)
    log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    root_logger = logging.getLogger("spps")
    root_logger.setLevel(log_level)

    if root_logger.handlers:
        return root_logger

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter(log_format, date_format))

    file_handler = logging.FileHandler(log_directory / "app.log", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(log_format, date_format))

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    return root_logger


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(f"spps.{name}")
