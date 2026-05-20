# CRISP-DM Phase 3 — Data Preparation

## Status: ✅ Complete

## Objectives

Transform raw CSV data into model-ready features with validation, imputation, and scaling.

## Pipeline Steps

| Step | Module | Description |
|------|--------|-------------|
| 1. Load | `src/data/loader.py` | CSV ingest with optional stratified sampling |
| 2. Validate | `src/data/validation.py` | Schema, ranges, grade labels |
| 3. Feature select | `src/data/preprocessor.py` | 3 behavioral features (no `total_score`) |
| 4. Impute | `SimpleImputer(strategy='median')` | Handle rare nulls |
| 5. Scale | `StandardScaler` | Normalize numeric features |
| 6. Engineer (optional) | `src/features/engineering.py` | `engagement_index` for EDA only |

## Feature Set (Production)

```
weekly_self_study_hours
attendance_percentage
class_participation
```

**Target:** `grade` (A, B, C, D, F)

## Data Splits

- **Train/test:** 80/20 stratified split (`TEST_SIZE=0.2`)
- **Sampling:** `TRAIN_SAMPLE_SIZE=50000` default for 1M-row dataset

## Quality Gates

```python
from src.data.validation import validate_dataset
validate_dataset(df)  # raises DataLoadError on failure
```

## Decision

**Proceed to Phase 4** — preprocessing pipeline integrated into sklearn `Pipeline` and persisted with model artifact.
