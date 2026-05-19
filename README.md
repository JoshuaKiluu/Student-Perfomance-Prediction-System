# Student Performance & Prediction System
### SMA 390 — Scientific Computing | Group Project

A Python-based machine learning system that analyses student academic performance data, builds predictive models, generates statistical visualisations, and produces a self-contained HTML dashboard report.

---

## Course Concepts Applied

| Concept | Where Used |
|---|---|
| NumPy arrays / matrices / vectors | `data_processor.py`, `model_trainer.py`, `visualizer.py` |
| Python data types & declarations | Throughout all modules |
| Control structures (if / for / while) | `main.py`, `model_trainer.py` |
| Functions & sub-routines | All modules |
| Sub-routine libraries (NumPy, Pandas, scikit-learn, Matplotlib) | All modules |
| Modules & separate compilation | `modules/` package |
| Numerical methods (Linear Regression, OLS) | `model_trainer.py` |
| Error analysis (RMSE, R², MAE) | `model_trainer.py` |
| Data simulation & modelling | `visualizer.py` |

---

## Project Structure

```
student_performance_system/
├── main.py                  # Entry point — runs full pipeline
├── report_generator.py      # HTML dashboard generator
├── requirements.txt
├── data/
│   └── student_performance.csv
├── models/                  # Saved model bundles (auto-created)
├── modules/
│   ├── __init__.py
│   ├── data_processor.py    # Load, clean, feature engineering
│   ├── model_trainer.py     # Regression & classification models
│   └── visualizer.py        # Matplotlib chart generation
└── screenshots/             # Generated charts (auto-created)
```

---

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
python main.py

# 3. Open the dashboard
open report.html   # macOS
# or double-click report.html in your file explorer

# 4. Interactive single-student prediction
python main.py --predict
```

---

## Models

### Score Prediction (Regression)
- **Linear Regression** — primary model, uses OLS to minimise sum of squared residuals
- **Ridge Regression** — L2-regularised variant to reduce overfitting

### Grade Classification
- **Random Forest** — ensemble of decision trees; provides feature importances
- **Logistic Regression** — probabilistic multi-class classifier

### Features
| Feature | Description |
|---|---|
| `weekly_self_study_hours` | Hours studied per week outside class |
| `attendance_percentage`   | % of classes attended |
| `class_participation`     | Participation score (0–10) |

### Target
| Target | Type |
|---|---|
| `total_score` | Continuous (0–100) — regression |
| `grade`       | Categorical (A/B/C/D/F) — classification |

---

## Dataset
- 1,000,000 synthetic student records (10,000 sampled for training)
- Columns: `student_id`, `weekly_self_study_hours`, `attendance_percentage`, `class_participation`, `total_score`, `grade`

---

## Output
- **`report.html`** — self-contained HTML dashboard with embedded charts and metrics
- **`screenshots/`** — individual PNG chart files
- **`models/`** — serialised model bundles (`.pkl`)
