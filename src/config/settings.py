"""Application configuration with .env support."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="Student Performance Prediction System", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    debug: bool = Field(default=True, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    data_path: Path = Field(default=PROJECT_ROOT / "data" / "student_performance.csv", alias="DATA_PATH")
    model_path: Path = Field(default=PROJECT_ROOT / "models" / "grade_classifier.joblib", alias="MODEL_PATH")
    log_dir: Path = Field(default=PROJECT_ROOT / "logs", alias="LOG_DIR")

    random_state: int = Field(default=42, alias="RANDOM_STATE")
    test_size: float = Field(default=0.2, alias="TEST_SIZE")
    train_sample_size: int = Field(default=50_000, alias="TRAIN_SAMPLE_SIZE")
    target_column: str = Field(default="grade", alias="TARGET_COLUMN")
    feature_columns: List[str] = Field(
        default=["weekly_self_study_hours", "attendance_percentage", "class_participation"],
        alias="FEATURE_COLUMNS",
    )

    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_reload: bool = Field(default=False, alias="API_RELOAD")
    cors_origins: str = Field(default="*", alias="CORS_ORIGINS")

    streamlit_server_port: int = Field(default=8501, alias="STREAMLIT_SERVER_PORT")
    api_base_url: str = Field(default="http://localhost:8000", alias="API_BASE_URL")

    @field_validator("data_path", "model_path", "log_dir", mode="before")
    @classmethod
    def resolve_paths(cls, value):
        path = Path(value)
        if not path.is_absolute():
            return PROJECT_ROOT / path
        return path

    @field_validator("feature_columns", mode="before")
    @classmethod
    def parse_feature_columns(cls, value):
        if isinstance(value, str):
            return [col.strip() for col in value.split(",") if col.strip()]
        return value

    @property
    def cors_origins_list(self) -> List[str]:
        if self.cors_origins == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
