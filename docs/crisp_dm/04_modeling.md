# CRISP-DM Phase 4 — Modeling

## Status: ✅ Complete

## Algorithm Selection

| Candidate | Rationale | Decision |
|-----------|-----------|----------|
| Logistic Regression | Interpretable baseline | Baseline option |
| Random Forest | Handles non-linearity, imbalance | **Selected** |
| XGBoost | Higher accuracy potential | Future iteration |

## Final Model

**RandomForestClassifier** inside sklearn `Pipeline`:

```python
Pipeline([
    ("preprocessor", ColumnTransformer(...)),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
    )),
])
```

## Training

```bash
python scripts/train.py
```

Artifact: `models/grade_classifier.joblib`

## Hyperparameters (v1)

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 200 |
| `max_depth` | 12 |
| `min_samples_leaf` | 5 |
| `class_weight` | balanced |
| `random_state` | 42 |

## Decision

**Proceed to Phase 5** — model trained and serialized; inference via `GradePredictor` and FastAPI.
