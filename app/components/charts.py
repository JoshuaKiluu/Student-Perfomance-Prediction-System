"""Reusable Plotly chart builders."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.components.styles import GRADE_COLORS


def grade_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["grade"].value_counts().reset_index()
    counts.columns = ["grade", "count"]
    fig = px.bar(
        counts,
        x="grade",
        y="count",
        color="grade",
        color_discrete_map=GRADE_COLORS,
        title="Grade Distribution",
    )
    fig.update_layout(showlegend=False, height=380)
    return fig


def study_vs_attendance(df: pd.DataFrame) -> go.Figure:
    sample = df.sample(min(2500, len(df)), random_state=42)
    fig = px.scatter(
        sample,
        x="weekly_self_study_hours",
        y="attendance_percentage",
        color="grade",
        size="class_participation",
        color_discrete_map=GRADE_COLORS,
        opacity=0.65,
        title="Study Hours vs Attendance",
    )
    fig.update_layout(height=400)
    return fig


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    numeric = [
        "weekly_self_study_hours",
        "attendance_percentage",
        "class_participation",
        "total_score",
    ]
    corr = df[numeric].corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Feature Correlation Heatmap",
        aspect="auto",
    )
    fig.update_layout(height=400)
    return fig


def probability_bars(probabilities: dict) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(probabilities.keys()),
                y=list(probabilities.values()),
                marker_color=[GRADE_COLORS.get(g, "#94a3b8") for g in probabilities],
                text=[f"{v:.0%}" for v in probabilities.values()],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Predicted Grade Probabilities",
        yaxis_title="Probability",
        yaxis_range=[0, 1],
        height=360,
        transition={"duration": 600},
    )
    return fig


def gauge_metric(value: float, title: str, max_val: float = 100) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title},
            gauge={
                "axis": {"range": [0, max_val]},
                "bar": {"color": "#2563eb"},
                "steps": [
                    {"range": [0, max_val * 0.4], "color": "#fee2e2"},
                    {"range": [max_val * 0.4, max_val * 0.7], "color": "#fef3c7"},
                    {"range": [max_val * 0.7, max_val], "color": "#d1fae5"},
                ],
            },
        )
    )
    fig.update_layout(height=220)
    return fig
