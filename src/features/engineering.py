"""Optional derived features for exploratory analysis."""

import pandas as pd


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    if {"weekly_self_study_hours", "attendance_percentage"}.issubset(enriched.columns):
        enriched["engagement_index"] = (
            enriched["weekly_self_study_hours"] * 0.4
            + enriched["attendance_percentage"] * 0.4
            + enriched.get("class_participation", 0) * 2.0
        )
    if "total_score" in enriched.columns:
        enriched["score_band"] = pd.cut(
            enriched["total_score"],
            bins=[0, 60, 75, 90, 100],
            labels=["at_risk", "developing", "proficient", "excellent"],
            include_lowest=True,
        )
    return enriched
