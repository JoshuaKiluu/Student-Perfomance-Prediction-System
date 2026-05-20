"""Streamlit dashboard — Student Performance Prediction System."""

import time
from pathlib import Path

import httpx
import streamlit as st

from app.components.pages import (
    page_about,
    page_architecture,
    page_model_metrics,
    page_overview,
    page_predict,
    render_header,
)
from app.components.styles import CUSTOM_CSS
from src.config.settings import get_settings
from src.data.loader import load_dataset
from src.models.predictor import GradePredictor

settings = get_settings()

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading dataset...")
def get_sample_data(n: int = 8000):
    return load_dataset(sample_size=n)


def predict_local(features: dict, _use_api: bool) -> dict:
    return GradePredictor().predict(features)


def predict_api(features: dict, use_api: bool) -> dict:
    if not use_api:
        return predict_local(features, False)
    url = f"{settings.api_base_url.rstrip('/')}/api/v1/predict"
    with httpx.Client(timeout=10.0) as client:
        response = client.post(url, json=features)
        response.raise_for_status()
        return response.json()


def predict_with_delay(features: dict, use_api: bool) -> dict:
    time.sleep(0.25)
    return predict_api(features, use_api)


def main():
    render_header()
    df = get_sample_data()

    st.sidebar.markdown('<p class="sidebar-brand">🎓 SPPS Navigation</p>', unsafe_allow_html=True)
    page = st.sidebar.radio(
        "Go to",
        ["Overview", "Predict", "Model Metrics", "Architecture", "About"],
        index=0,
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("**System**")
    st.sidebar.caption(f"API: `{settings.api_base_url}`")
    st.sidebar.caption(f"Model: `{settings.model_path.name}`")
    st.sidebar.caption(f"Env: `{settings.app_env}`")

    pages = {
        "Overview": lambda: page_overview(df),
        "Predict": lambda: page_predict(predict_with_delay),
        "Model Metrics": page_model_metrics,
        "Architecture": page_architecture,
        "About": page_about,
    }
    pages[page]()


if __name__ == "__main__":
    main()
