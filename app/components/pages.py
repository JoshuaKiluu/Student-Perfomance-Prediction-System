"""Streamlit page renderers."""

from pathlib import Path

import httpx
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from app.components.charts import (
    correlation_heatmap,
    gauge_metric,
    grade_distribution,
    probability_bars,
    study_vs_attendance,
)
from app.components.styles import GRADE_COLORS
from src.config.settings import get_settings
from src.features.engineering import add_derived_features
from src.models.predictor import GradePredictor

settings = get_settings()
ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"


def render_header():
    st.markdown(
        """
        <div class="main-header">
            <h1 style="margin:0;">🎓 Student Performance Prediction System</h1>
            <p style="margin:0.5rem 0 0; opacity:0.92;">
                Enterprise ML platform · CRISP-DM · FastAPI · Streamlit · Docker
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_overview(df: pd.DataFrame):
    st.subheader("📊 Dataset Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (f"{len(df):,}", "Records"),
        (str(df["grade"].nunique()), "Grades"),
        (f"{df['attendance_percentage'].mean():.1f}%", "Avg Attendance"),
        (f"{df['weekly_self_study_hours'].mean():.1f}h", "Study Hours"),
        (f"{df['class_participation'].mean():.1f}", "Participation"),
    ]
    for col, (val, label) in zip([c1, c2, c3, c4, c5], cards):
        col.markdown(f'<div class="metric-card"><h3>{val}</h3><p>{label}</p></div>', unsafe_allow_html=True)

    st.plotly_chart(grade_distribution(df), use_container_width=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(study_vs_attendance(df), use_container_width=True)
    with col_b:
        st.plotly_chart(correlation_heatmap(df), use_container_width=True)

    enriched = add_derived_features(df)
    if "engagement_index" in enriched.columns:
        fig = px.box(
            enriched,
            x="grade",
            y="engagement_index",
            color="grade",
            color_discrete_map=GRADE_COLORS,
            title="Engagement Index by Grade",
        )
        st.plotly_chart(fig, use_container_width=True)

    if (REPORTS / "eda_summary.json").exists():
        st.info("Full EDA report: `reports/eda_report.md`")


def page_predict(predict_fn):
    st.subheader("🔮 Grade Prediction")
    use_api = st.toggle("Use FastAPI backend", value=False)

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        study = c1.slider("Weekly self-study hours", 0.0, 40.0, 15.0, 0.5)
        attendance = c2.slider("Attendance %", 0.0, 100.0, 85.0, 0.5)
        participation = c3.slider("Class participation (0–10)", 0.0, 10.0, 5.0, 0.1)
        submitted = st.form_submit_button("Predict Grade", type="primary", use_container_width=True)

    if submitted:
        features = {
            "weekly_self_study_hours": study,
            "attendance_percentage": attendance,
            "class_participation": participation,
        }
        with st.spinner("Running inference..."):
            try:
                result = predict_fn(features, use_api)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

        grade = result["predicted_grade"]
        color = GRADE_COLORS.get(grade, "#64748b")
        st.markdown(
            f'<p style="font-size:1.1rem;">Predicted Grade</p>'
            f'<span class="grade-pill" style="background:{color}">{grade}</span>',
            unsafe_allow_html=True,
        )

        g1, g2, g3 = st.columns(3)
        g1.plotly_chart(gauge_metric(study, "Study Hours", 40), use_container_width=True)
        g2.plotly_chart(gauge_metric(attendance, "Attendance %"), use_container_width=True)
        g3.plotly_chart(gauge_metric(participation * 10, "Participation (×10)", 100), use_container_width=True)

        if result.get("probabilities"):
            st.plotly_chart(probability_bars(result["probabilities"]), use_container_width=True)


def page_model_metrics():
    st.subheader("📈 Model Performance")
    model_path = settings.model_path
    if not model_path.exists():
        st.warning("Train the model first: `python scripts/train.py`")
        return

    artifact = joblib.load(model_path)
    metrics = artifact.get("metrics", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
    c2.metric("F1 Macro", f"{metrics.get('f1_macro', 0):.4f}")
    c3.metric("Train Rows", f"{metrics.get('train_rows', 0):,}")
    c4.metric("Test Rows", f"{metrics.get('test_rows', 0):,}")

    cm_path = REPORTS / "confusion_matrix.png"
    if cm_path.exists():
        st.image(str(cm_path), caption="Confusion Matrix", use_container_width=True)
    elif metrics.get("confusion_matrix"):
        labels = metrics.get("labels", metrics.get("classes", []))
        fig = px.imshow(
            metrics["confusion_matrix"],
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Confusion Matrix",
        )
        fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
        st.plotly_chart(fig, use_container_width=True)

    eval_path = REPORTS / "evaluation_report.md"
    if eval_path.exists():
        st.markdown(eval_path.read_text(encoding="utf-8"))


def page_architecture():
    st.subheader("🏗 System Architecture")
    svg_path = ROOT / "docs" / "assets" / "architecture.svg"
    if svg_path.exists():
        st.image(str(svg_path), use_container_width=True)
    st.markdown(
        """
        ```mermaid
        flowchart TB
            subgraph Data
                CSV[(student_performance.csv)]
            end
            subgraph ML Pipeline
                VAL[Validation] --> ETL[Loader]
                ETL --> PREP[Preprocessor]
                PREP --> RF[Random Forest]
                RF --> ART[(grade_classifier.joblib)]
            end
            subgraph Serving
                API[FastAPI :8000]
                UI[Streamlit :8501]
            end
            CSV --> VAL
            ART --> API
            ART --> UI
            API --> UI
        ```
        """
    )


def page_about():
    st.subheader("ℹ️ Project Info")
    st.markdown(
        """
        **Student Performance Prediction System** predicts letter grades from:
        - Weekly self-study hours
        - Attendance percentage
        - Class participation

        **Stack:** Python · scikit-learn · FastAPI · Streamlit · Docker · pytest

        **CRISP-DM:** All 6 phases documented in `docs/crisp_dm/`.

        **Commands:**
        ```bash
        python scripts/run_eda.py
        python scripts/train.py
        python scripts/evaluate.py
        pytest
        ```
        """
    )
