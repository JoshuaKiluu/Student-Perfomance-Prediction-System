"""
main.py — Student Performance & Prediction System
==================================================
SMA 390 Group Project | Scientific Computing with Python
Dr. Bernard Ondara | 2025

Applies all core course topics:
  ✓ NumPy arrays / matrices / vectors          (Lecture 1 & 2)
  ✓ Python data types & declarations           (Lecture 2)
  ✓ Control structures (if/elif/for/while)     (Lecture 3)
  ✓ Functions & sub-routine libraries          (Lecture 4)
  ✓ Modules & separate compilation             (Lectures 4 & 5)
  ✓ Numerical methods (regression, OLS)        (Lecture 1)
  ✓ Error analysis (RMSE, R², MAE)             (Lecture 1)
  ✓ Matplotlib visualisation                   (Lecture 4)
  ✓ Pandas DataFrames                          (Lecture 4)
  ✓ scikit-learn ML algorithms                 (Lecture 6)
"""

import sys
import os
import numpy as np

# ── Ensure modules are importable when running from project root ─────────────
sys.path.insert(0, os.path.dirname(__file__))
from modules.data_processor import (
    load_data, clean_data, get_feature_matrix,
    descriptive_stats, grade_distribution,
)
from modules.model_trainer import (
    train_regression, train_classifier,
    predict_student, save_models,
)
from modules.visualizer import generate_all
from report_generator import build_html_report


# ── Constants ────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join(os.path.dirname(__file__), "data", "student_performance.csv")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "models")
CHARTS_DIR  = os.path.join(os.path.dirname(__file__), "screenshots")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "report.html")


# ── Utility: coloured console output ────────────────────────────────────────
GREEN  = "\033[92m"
CYAN   = "\033[96m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def banner(msg: str, color: str = CYAN) -> None:
    width = 62
    print(f"\n{color}{BOLD}{'─' * width}{RESET}")
    print(f"{color}{BOLD}  {msg}{RESET}")
    print(f"{color}{BOLD}{'─' * width}{RESET}")

def info(label: str, value) -> None:
    print(f"  {YELLOW}{label:<30}{RESET} {value}")


# ════════════════════════════════════════════════════════════════════════════
def main():
    banner("SMA 390 — Student Performance & Prediction System", GREEN)

    # ── Step 1: Load & clean data ────────────────────────────────────────────
    banner("Step 1 │ Loading & Cleaning Data")
    print(f"  Source: {DATA_PATH}")
    df_raw = load_data(DATA_PATH, sample_size=10_000)
    df     = clean_data(df_raw)
    print(f"  Raw rows : {len(df_raw):,}")
    print(f"  Clean rows: {len(df):,}")
    print(f"  Columns  : {list(df.columns)}")

    # ── Step 2: Descriptive statistics ──────────────────────────────────────
    banner("Step 2 │ Descriptive Statistics")
    stats = descriptive_stats(df)
    for col, s in stats.items():
        print(f"\n  [{col}]")
        for k, v in s.items():
            info(f"    {k}", f"{v:.3f}")

    grade_dist = grade_distribution(df)
    banner("Grade Distribution")
    for g, cnt in grade_dist.items():
        bar = "█" * (cnt // 50)
        print(f"  {g}  {bar} {cnt}")

    # ── Step 3: Feature engineering ─────────────────────────────────────────
    banner("Step 3 │ Feature Matrix (NumPy arrays)")
    X, y_score, y_grade, feature_names = get_feature_matrix(df)
    print(f"  X shape (matrix)    : {X.shape}  — {feature_names}")
    print(f"  y_score shape (vec) : {y_score.shape}")
    print(f"  y_grade shape (vec) : {y_grade.shape}")
    print(f"  Grade classes       : {np.unique(y_grade)}")

    # ── Step 4: Train regression model ──────────────────────────────────────
    banner("Step 4 │ Training Regression Models")
    reg_bundle = train_regression(X, y_score)
    m = reg_bundle["metrics"]
    print("\n  ── Linear Regression ──")
    info("R² Score",   f"{m['linear_regression']['r2']:.4f}")
    info("RMSE",       f"{m['linear_regression']['rmse']:.4f}")
    info("MAE",        f"{m['linear_regression']['mae']:.4f}")
    info("CV R² Mean", f"{m['linear_regression']['cv_r2_mean']:.4f} "
                       f"± {m['linear_regression']['cv_r2_std']:.4f}")
    print("\n  ── Ridge Regression ──")
    info("R² Score", f"{m['ridge_regression']['r2']:.4f}")
    info("RMSE",     f"{m['ridge_regression']['rmse']:.4f}")
    info("MAE",      f"{m['ridge_regression']['mae']:.4f}")
    print("\n  ── Coefficients ──")
    for name, coef in zip(feature_names, reg_bundle["coefficients"]):
        info(name, f"{coef:.4f}")
    info("Intercept", f"{reg_bundle['intercept']:.4f}")

    # ── Step 5: Train classification model ──────────────────────────────────
    banner("Step 5 │ Training Classification Models")
    clf_bundle = train_classifier(X, y_grade)
    mc = clf_bundle["metrics"]
    info("Random Forest Accuracy",     f"{mc['random_forest']['accuracy']:.4f}")
    info("Logistic Regression Accuracy", f"{mc['logistic_regression']['accuracy']:.4f}")
    print("\n  ── Feature Importances ──")
    for name, imp in zip(feature_names, clf_bundle["feature_importances"]):
        bar = "█" * int(imp * 40)
        info(name, f"{bar}  {imp:.4f}")

    # ── Step 6: Sample predictions ──────────────────────────────────────────
    banner("Step 6 │ Sample Predictions")
    sample_students = [
        ("High performer",  25.0, 95.0, 9.0),
        ("Average student", 12.0, 78.0, 5.0),
        ("At-risk student",  3.0, 55.0, 2.0),
    ]
    for label, sh, att, par in sample_students:
        result = predict_student(sh, att, par, reg_bundle, clf_bundle)
        print(f"\n  [{label}]  hrs={sh}, att={att}%, par={par}")
        info("  Predicted Score", f"{result['predicted_score']:.1f}")
        info("  Predicted Grade", result["predicted_grade"])
        proba_str = "  ".join(
            f"{g}:{p:.0%}" for g, p in sorted(
                result["grade_probabilities"].items())
        )
        info("  Grade Proba",    proba_str)

    # ── Step 7: Generate charts ──────────────────────────────────────────────
    banner("Step 7 │ Generating Visualisations")
    chart_paths = generate_all(df, grade_dist, reg_bundle, clf_bundle,
                               feature_names, CHARTS_DIR)
    for name, path in chart_paths.items():
        info(name, f"✓  {path}")

    # ── Step 8: Save models ──────────────────────────────────────────────────
    banner("Step 8 │ Saving Models")
    save_models(reg_bundle, clf_bundle, MODELS_DIR)
    info("Saved to", MODELS_DIR)

    # ── Step 9: Build HTML report ────────────────────────────────────────────
    banner("Step 9 │ Generating HTML Dashboard Report")
    build_html_report(
        df=df,
        stats=stats,
        grade_dist=grade_dist,
        reg_bundle=reg_bundle,
        clf_bundle=clf_bundle,
        feature_names=feature_names,
        chart_paths=chart_paths,
        sample_students=sample_students,
        out_path=REPORT_PATH,
    )
    info("Report saved to", REPORT_PATH)

    banner("✓  All Steps Complete!", GREEN)
    print(f"\n  Open {REPORT_PATH} in a browser to view the full dashboard.\n")


# ── Interactive prediction REPL ──────────────────────────────────────────────
def interactive_mode():
    """
    Simple command-line tool for individual student predictions.
    Demonstrates: while loop, try/except, input(), float() conversion.
    """
    from modules.model_trainer import load_models
    reg_bundle, clf_bundle = load_models(MODELS_DIR)

    banner("Interactive Prediction Mode  (type 'quit' to exit)", YELLOW)
    while True:
        try:
            inp = input("\n  Weekly study hours    : ").strip()
            if inp.lower() == "quit":
                break
            study_hours   = float(inp)
            attendance    = float(input("  Attendance percentage : "))
            participation = float(input("  Class participation   : "))

            result = predict_student(study_hours, attendance, participation,
                                     reg_bundle, clf_bundle)
            print(f"\n  {'─'*40}")
            print(f"  Predicted Score : {GREEN}{result['predicted_score']:.1f}{RESET}")
            print(f"  Predicted Grade : {GREEN}{result['predicted_grade']}{RESET}")
            print(f"  Grade Probabilities:")
            for g, p in sorted(result["grade_probabilities"].items()):
                bar = "█" * int(p * 20)
                print(f"    {g}  {bar:<22} {p:.1%}")
        except ValueError:
            print(f"  {YELLOW}Please enter valid numeric values.{RESET}")
        except KeyboardInterrupt:
            break

    print("\n  Goodbye!\n")


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--predict":
        interactive_mode()
    else:
        main()
