# Deployment Guide

Deploy the **Student Performance Prediction System** to Streamlit Cloud, Render, Railway, or Docker.

---

## Prerequisites

1. Train the model locally (or in CI):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env
python scripts/train.py
```

2. Verify artifacts:
   - `models/grade_classifier.joblib` exists
   - `pytest` passes

---

## Docker (Local / Production)

### Build & run with Compose

```bash
docker compose up --build
```

| Service | URL |
|---------|-----|
| FastAPI | http://localhost:8000 |
| API Docs | http://localhost:8000/docs |
| Streamlit | http://localhost:8501 |

**API endpoints:** `/health` · `/api/v1/predict` · `/api/v1/predict/batch` · `/api/v1/metrics` · `/api/v1/model/info`

### Train inside Docker

```bash
docker compose run --rm train
```

### Single Dockerfile

```bash
docker build -t spps-api --target api .
docker run -p 8000:8000 -v ./models:/app/models spps-api
```

---

## Streamlit Cloud

1. Push repo to GitHub (include trained `models/grade_classifier.joblib` or run training in CI).
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. **New app** → select repo → main file: `app/main.py`.
4. Add secrets (Settings → Secrets):

```toml
API_BASE_URL = "https://your-api.onrender.com"
```

5. Deploy. Dashboard uses local model if API is unavailable.

---

## Render

### Web Service (FastAPI)

| Setting | Value |
|---------|-------|
| **Environment** | Docker |
| **Dockerfile Path** | `./Dockerfile` |
| **Docker Target** | `api` |
| **Port** | `8000` |
| **Health Check** | `/health` |

**Environment variables:**

```
APP_ENV=production
MODEL_PATH=models/grade_classifier.joblib
CORS_ORIGINS=*
```

### Background Worker (optional training)

```bash
python scripts/train.py
```

Run once after deploy or in Render Shell.

### Static Site / Second Service (Streamlit)

Deploy a second Render service:

| Setting | Value |
|---------|-------|
| **Start Command** | `streamlit run app/main.py --server.port=$PORT --server.address=0.0.0.0` |
| **Port** | `$PORT` |

Set `API_BASE_URL` to your Render API URL.

---

## Railway (Optional)

1. **New Project** → Deploy from GitHub.
2. Add two services from the same repo:

**API service**

- Dockerfile target: `api`
- Public networking on port 8000
- Volume (optional): `/app/models` for persistence

**Streamlit service**

- Start: `streamlit run app/main.py --server.port=$PORT --server.address=0.0.0.0`
- Env: `API_BASE_URL=https://<api-service>.up.railway.app`

3. Run training via Railway CLI or one-off job:

```bash
railway run python scripts/train.py
```

---

## Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_PATH` | `data/student_performance.csv` | Training data |
| `MODEL_PATH` | `models/grade_classifier.joblib` | Model artifact |
| `TRAIN_SAMPLE_SIZE` | `50000` | Rows sampled for training |
| `API_BASE_URL` | `http://localhost:8000` | Streamlit → API URL |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## CI/CD Recommendations

```yaml
# .github/workflows/ci.yml (suggested)
- pip install -r requirements.txt
- pytest
- python scripts/train.py
- docker build .
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `503 Model not found` | Run `python scripts/train.py` |
| Streamlit can't reach API | Set `API_BASE_URL`; disable API toggle |
| OOM on training | Lower `TRAIN_SAMPLE_SIZE` in `.env` |
| CORS errors | Set `CORS_ORIGINS` to your frontend domain |
