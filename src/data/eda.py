"""Exploratory data analysis utilities (CRISP-DM Phase 2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.settings import get_settings
from src.data.loader import load_dataset
from src.utils.logger import get_logger

logger = get_logger("data.eda")

NUMERIC_FEATURES = [
    "weekly_self_study_hours",
    "attendance_percentage",
    "class_participation",
    "total_score",
]


def detect_outliers_iqr(series: pd.Series, factor: float = 1.5) -> dict[str, Any]:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    mask = (series < lower) | (series > upper)
    return {
        "column": series.name,
        "outlier_count": int(mask.sum()),
        "outlier_pct": float(mask.mean() * 100),
        "lower_bound": float(lower),
        "upper_bound": float(upper),
    }


def analyze_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    settings = get_settings()

    missing = df.isnull().sum().to_dict()
    grade_counts = df[settings.target_column].value_counts().to_dict()
    memory_mb = df.memory_usage(deep=True).sum() / (1024**2)

    numeric_stats = df[NUMERIC_FEATURES].describe().round(3).to_dict()
    correlations = df[NUMERIC_FEATURES + [settings.target_column]].copy()
    correlations[settings.target_column] = pd.Categorical(correlations[settings.target_column]).codes
    corr_matrix = correlations.corr(numeric_only=True).round(3).to_dict()

    outliers = [detect_outliers_iqr(df[col]) for col in NUMERIC_FEATURES if col in df.columns]

    report = {
        "rows_analyzed": len(df),
        "columns": list(df.columns),
        "memory_mb": round(memory_mb, 2),
        "missing_values": {k: int(v) for k, v in missing.items()},
        "grade_distribution": {str(k): int(v) for k, v in grade_counts.items()},
        "numeric_summary": numeric_stats,
        "correlation_matrix": corr_matrix,
        "outliers_iqr": outliers,
        "data_quality_score": _quality_score(df, missing),
    }
    logger.info("EDA complete | rows=%d quality=%.1f", len(df), report["data_quality_score"])
    return report


def run_eda(sample_size: int = 20_000) -> dict[str, Any]:
    df = load_dataset(sample_size=sample_size)
    return analyze_dataframe(df)


def _quality_score(df: pd.DataFrame, missing: dict) -> float:
    missing_penalty = sum(missing.values()) / max(len(df) * len(df.columns), 1) * 100
    return round(max(0.0, 100.0 - missing_penalty), 1)


def save_eda_report(report: dict, output_dir: Path | None = None) -> Path:
    settings = get_settings()
    out_dir = output_dir or (Path(__file__).resolve().parents[2] / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "eda_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = out_dir / "eda_report.md"
    md_lines = [
        "# EDA Report — Student Performance Dataset\n",
        f"- **Rows analyzed:** {report['rows_analyzed']:,}",
        f"- **Memory:** {report['memory_mb']} MB",
        f"- **Data quality score:** {report['data_quality_score']}/100\n",
        "## Grade Distribution\n",
        "| Grade | Count |",
        "|-------|-------|",
    ]
    total = sum(report["grade_distribution"].values())
    for grade, count in sorted(report["grade_distribution"].items()):
        pct = count / total * 100
        md_lines.append(f"| {grade} | {count:,} ({pct:.1f}%) |")

    md_lines.extend(["\n## Missing Values\n"])
    for col, val in report["missing_values"].items():
        md_lines.append(f"- `{col}`: {val}")

    md_lines.extend(["\n## Outliers (IQR)\n", "| Feature | Outliers | % |", "|---------|----------|---|"])
    for row in report["outliers_iqr"]:
        md_lines.append(f"| {row['column']} | {row['outlier_count']:,} | {row['outlier_pct']:.2f}% |")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("EDA reports saved to %s", out_dir)
    return out_dir
