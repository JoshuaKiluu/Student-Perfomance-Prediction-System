# System Architecture

## High-Level Diagram

![System Architecture](assets/architecture.svg)

```mermaid
flowchart TB
    subgraph Data Layer
        CSV[(student_performance.csv)]
    end

    subgraph ML Pipeline
        LOAD[Data Loader]
        PREP[Preprocessor]
        RF[Random Forest Classifier]
        ART[(grade_classifier.joblib)]
    end

    subgraph Serving Layer
        API[FastAPI :8000]
        UI[Streamlit :8501]
    end

    subgraph Deployment
        DOCKER[Docker / Compose]
        RENDER[Render.com]
        STCLOUD[Streamlit Cloud]
        RAILWAY[Railway - optional]
    end

    CSV --> LOAD --> PREP --> RF --> ART
    ART --> API
    ART --> UI
    API --> UI
    DOCKER --> API
    DOCKER --> UI
    RENDER --> API
    STCLOUD --> UI
```

## Component Responsibilities

| Component | Path | Responsibility |
|-----------|------|----------------|
| Config | `src/config/settings.py` | `.env` driven settings |
| Data loader | `src/data/loader.py` | CSV ingest + sampling |
| Trainer | `src/models/trainer.py` | Fit & persist pipeline |
| Predictor | `src/models/predictor.py` | Load artifact & infer |
| API | `api/main.py` | REST `/api/v1/predict` |
| Dashboard | `app/main.py` | Interactive UI & charts |

## Request Flow (Prediction)

1. Client sends JSON features to `POST /api/v1/predict`.
2. FastAPI validates payload via Pydantic schema.
3. `GradePredictor` loads sklearn `Pipeline` (preprocessor + classifier).
4. Response returns `predicted_grade` + class probabilities.
