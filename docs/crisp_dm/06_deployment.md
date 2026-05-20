# CRISP-DM Phase 6 — Deployment

## Status: ✅ Complete

## Deployment Targets

| Platform | Component | Status |
|----------|-----------|--------|
| Docker Compose | API + Streamlit | ✅ |
| Render | FastAPI (Docker) | ✅ Documented |
| Streamlit Cloud | Dashboard | ✅ Documented |
| Railway | Optional dual-service | ✅ Documented |
| GitHub Actions | CI (pytest + train smoke) | ✅ |

## Serving Architecture

```
grade_classifier.joblib
        ├── FastAPI  :8000  (/api/v1/predict, /predict/batch, /metrics, /model/info)
        └── Streamlit :8501  (Overview, Predict, Model Metrics, Architecture)
```

## Operational Checklist

- [x] Environment config via `.env`
- [x] Structured logging (`logs/app.log`)
- [x] Custom exceptions + API error handlers
- [x] Health endpoint `/health`
- [x] CORS middleware
- [x] Multi-stage Dockerfile
- [x] `deployment.md` runbook

## Monitoring (Recommended for Production)

- Log prediction latency and error rates
- Track input feature distributions for drift
- Schedule weekly retraining with `scripts/train.py`
- Alert when macro F1 drops below threshold on holdout set

## Decision

**Project deployment-ready** — all CRISP-DM phases complete for portfolio MVP.
