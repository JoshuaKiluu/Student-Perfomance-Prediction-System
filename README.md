# 🎓 Student Performance Prediction System

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Tests-pytest-brightgreen)](tests/)
[![CRISP-DM](https://img.shields.io/badge/CRISP--DM-6%2F6%20Complete-purple)](docs/crisp_dm/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end **machine learning system** that predicts student letter grades (A–F) from behavioral features—weekly study hours, attendance, and class participation. Portfolio-grade project with full CRISP-DM documentation, FastAPI service, Streamlit dashboard, Docker deployment, and automated reports.

---

## ✨ Features

- **ML Pipeline** — Validation → imputation → scaling → Random Forest
- **FastAPI** — `/predict`, `/predict/batch`, `/metrics`, `/model/info`, `/health`
- **Streamlit Dashboard** — EDA charts, animated UI, gauges, model metrics page
- **CRISP-DM** — All 6 phases documented with generated reports
- **Config** — `.env` via `pydantic-settings`
- **Logging & Exceptions** — Structured logs + typed API errors
- **Tests** — 12+ pytest cases
- **Docker** — Multi-stage build + Compose
- **CI** — GitHub Actions workflow

---

## 📸 Screenshots

| Dashboard Overview | Grade Prediction | API Docs |
|--------------------|------------------|----------|
| ![Dashboard](screenshots/dashboard_home.png) | ![Predict](screenshots/predictions_page.png) | ![API](screenshots/api_docs.png) |

Regenerate placeholders: `python scripts/generate_screenshots.py`

---

## 🏗 Architecture

![Architecture](docs/assets/architecture.svg)

See [docs/architecture.md](docs/architecture.md) and [docs/crisp_dm/06_deployment.md](docs/crisp_dm/06_deployment.md).

---

## 📁 Project Structure

```
Student-Perfomance-Prediction-System/
├── api/                      # FastAPI service
├── app/                      # Streamlit dashboard + components
├── data/                     # Dataset
├── docs/crisp_dm/            # Phases 1–6 (complete)
├── docs/assets/              # Architecture SVG
├── models/                   # grade_classifier.joblib
├── reports/                  # EDA + evaluation reports
├── scripts/                  # train, eda, evaluate, screenshots
├── src/                      # ML core package
├── tests/                    # pytest suite
├── Dockerfile
├── docker-compose.yml
└── deployment.md
```

---

## 🚀 Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env

# Full pipeline
python scripts/run_eda.py
python scripts/train.py
python scripts/evaluate.py
pytest

# Run services
uvicorn api.main:app --reload --port 8000
streamlit run app/main.py
```

| Service | URL |
|---------|-----|
| API | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |

**Makefile:** `make all` runs EDA + train + test + screenshots.

---

## 🔮 API Examples

**Single prediction:**

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d "{\"weekly_self_study_hours\": 18, \"attendance_percentage\": 92, \"class_participation\": 6.5}"
```

**Batch prediction:**

```bash
curl -X POST http://localhost:8000/api/v1/predict/batch \
  -H "Content-Type: application/json" \
  -d "{\"students\": [{\"weekly_self_study_hours\": 18, \"attendance_percentage\": 92, \"class_participation\": 6.5}]}"
```

---

## 📊 CRISP-DM Progress

| Phase | Document | Status |
|-------|----------|--------|
| 1. Business Understanding | [01_business_understanding.md](docs/crisp_dm/01_business_understanding.md) | ✅ |
| 2. Data Understanding | [02_data_understanding.md](docs/crisp_dm/02_data_understanding.md) | ✅ |
| 3. Data Preparation | [03_data_preparation.md](docs/crisp_dm/03_data_preparation.md) | ✅ |
| 4. Modeling | [04_modeling.md](docs/crisp_dm/04_modeling.md) | ✅ |
| 5. Evaluation | [05_evaluation.md](docs/crisp_dm/05_evaluation.md) | ✅ |
| 6. Deployment | [06_deployment.md](docs/crisp_dm/06_deployment.md) | ✅ |

**Reports:** `reports/eda_report.md` · `reports/evaluation_report.md` · `reports/confusion_matrix.png`

---

## ☁️ Deployment

See **[deployment.md](deployment.md)** for Streamlit Cloud, Render, Railway, and Docker.

```bash
docker compose up --build
```

---

## ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `TRAIN_SAMPLE_SIZE` | 50000 | Training sample from 1M-row CSV |
| `MODEL_PATH` | models/grade_classifier.joblib | Model artifact |
| `API_BASE_URL` | http://localhost:8000 | Streamlit → API |
| `LOG_LEVEL` | INFO | Logging verbosity |

---

## 📄 License

MIT — see [LICENSE](LICENSE).
