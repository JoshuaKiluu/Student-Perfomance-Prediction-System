# CRISP-DM Phase 1 — Business Understanding

## 1. Project Charter

| Item | Detail |
|------|--------|
| **Project Name** | Student Performance Prediction System (SPPS) |
| **Sponsor** | Educational institutions / learning analytics teams |
| **Owner** | Data Science & MLOps Engineering |
| **Status** | Phase 1 — Business Understanding |

## 2. Business Problem

Educational institutions struggle to identify students at risk of underperformance **before** final exams. Reactive interventions (after grades are posted) reduce impact and increase dropout risk.

**Core question:** *Can we predict a student's letter grade (A–D) from behavioral signals—study hours, attendance, and class participation—so advisors can intervene early?*

## 3. Business Objectives

| # | Objective | Success Metric |
|---|-----------|----------------|
| 1 | Early identification of at-risk students | ≥85% recall on grade D/C/F classes |
| 2 | Reduce advisor manual screening time | 50% reduction in triage workload |
| 3 | Deploy actionable predictions | API latency < 200ms p95 |
| 4 | Portfolio-grade MLOps delivery | CI tests pass; model versioned & containerized |

## 4. Success Criteria (SMART)

- **Specific:** Predict letter grade (A, B, C, D, F) from 3 behavioral features.
- **Measurable:** Macro F1 ≥ 0.80 on hold-out test set.
- **Achievable:** Dataset contains 1M+ labeled student records.
- **Relevant:** Aligns with learning analytics and student success programs.
- **Time-bound:** MVP deployable to Streamlit Cloud / Render within sprint.

## 5. Stakeholders

| Stakeholder | Role | Interest |
|-------------|------|----------|
| Academic advisors | End users | Early alerts, intervention lists |
| Faculty | Data providers | Class participation, attendance |
| IT / MLOps | Operators | Secure API, monitoring, retraining |
| Students | Indirect beneficiaries | Timely support (privacy preserved) |

## 6. Current State vs Target State

```mermaid
flowchart LR
    subgraph Current
        A[Manual spreadsheet review] --> B[Reactive interventions]
    end
    subgraph Target
        C[Automated ML scoring] --> D[Risk-ranked dashboard]
        D --> E[Proactive advisor outreach]
    end
```

## 7. Constraints & Assumptions

### Constraints
- No PII beyond anonymized `student_id` in production API payloads.
- Model must run on CPU (cost-effective cloud hosting).
- GDPR/FERPA-aligned data handling required for real deployments.

### Assumptions
- Historical behavioral data is representative of future cohorts.
- Features are collected consistently across courses.
- Letter grades remain the institutional grading standard.

## 8. Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Data leakage (e.g., using `total_score`) | Inflated accuracy | Exclude post-hoc scores from training features |
| Class imbalance | Poor minority-class recall | `class_weight='balanced'` in Random Forest |
| Concept drift | Degrading predictions | Scheduled retraining pipeline + monitoring |
| Over-reliance on automation | Ethical harm | Human-in-the-loop advisor review |

## 9. Project Plan (CRISP-DM Roadmap)

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 1. Business Understanding | This document | ✅ Complete |
| 2. Data Understanding | EDA notebook, data dictionary | ✅ |
| 3. Data Preparation | Preprocessing pipeline | ✅ |
| 4. Modeling | Trained `grade_classifier.joblib` | ✅ |
| 5. Evaluation | Metrics report, confusion matrix | ✅ |
| 6. Deployment | FastAPI + Streamlit + Docker | ✅ |

## 10. Decision: Proceed to Phase 2?

**Recommendation: YES** — Business value is clear, data is available, and technical feasibility is high. Proceed to **Data Understanding** with formal EDA and data quality assessment.

---

*Document version: 1.0 | Last updated: 2026-05-20*
