"""
visualizer.py
-------------
Generates all charts and saves them to the screenshots/ folder.
Applies: Matplotlib (Lecture 4, Section 3.1), NumPy arrays, control structures.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Colour palette ──────────────────────────────────────────────────────────
PALETTE = {
    "A": "#2ecc71", "B": "#3498db", "C": "#f39c12",
    "D": "#e67e22", "F": "#e74c3c",
}
BG       = "#0f1117"
CARD     = "#1a1f2e"
ACCENT   = "#6c63ff"
TEXT     = "#e0e0e0"
GRID     = "#2a2f3f"

def _style():
    plt.rcParams.update({
        "figure.facecolor":  BG,
        "axes.facecolor":    CARD,
        "axes.edgecolor":    GRID,
        "axes.labelcolor":   TEXT,
        "xtick.color":       TEXT,
        "ytick.color":       TEXT,
        "text.color":        TEXT,
        "grid.color":        GRID,
        "grid.alpha":        0.5,
        "font.family":       "monospace",
        "axes.titlesize":    13,
        "axes.labelsize":    11,
    })


def save_grade_distribution(grade_dist: dict, out_dir: str) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
    grades = list(grade_dist.keys())
    counts = list(grade_dist.values())
    colors = [PALETTE.get(g, ACCENT) for g in grades]
    bars = ax.bar(grades, counts, color=colors, edgecolor=BG, linewidth=1.5,
                  width=0.6, zorder=3)
    ax.set_title("Grade Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Grade")
    ax.set_ylabel("Number of Students")
    ax.grid(axis="y", zorder=0)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,
                str(count), ha="center", va="bottom", fontsize=10, color=TEXT)
    fig.tight_layout()
    path = os.path.join(out_dir, "grade_distribution.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def save_score_histogram(df, out_dir: str) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
    scores = df["total_score"].values
    ax.hist(scores, bins=30, color=ACCENT, edgecolor=BG, alpha=0.9, zorder=3)
    ax.axvline(np.mean(scores), color="#f1c40f", linestyle="--",
               linewidth=1.8, label=f"Mean: {np.mean(scores):.1f}")
    ax.axvline(np.median(scores), color="#e74c3c", linestyle="--",
               linewidth=1.8, label=f"Median: {np.median(scores):.1f}")
    ax.set_title("Total Score Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Total Score")
    ax.set_ylabel("Frequency")
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax.grid(axis="y", zorder=0)
    fig.tight_layout()
    path = os.path.join(out_dir, "score_histogram.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def save_scatter_study_vs_score(df, out_dir: str) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=BG)
    grade_list = df["grade"].unique()
    for grade in sorted(grade_list):
        sub = df[df["grade"] == grade]
        ax.scatter(sub["weekly_self_study_hours"], sub["total_score"],
                   c=PALETTE.get(grade, ACCENT), label=grade,
                   alpha=0.55, s=18, edgecolors="none", zorder=3)
    # Trend line using NumPy polyfit (numerical method from course)
    m, b = np.polyfit(df["weekly_self_study_hours"], df["total_score"], 1)
    x_line = np.linspace(df["weekly_self_study_hours"].min(),
                         df["weekly_self_study_hours"].max(), 200)
    ax.plot(x_line, m * x_line + b, color="#f1c40f",
            linewidth=2, linestyle="--", label="Trend", zorder=4)
    ax.set_title("Study Hours vs Total Score", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Weekly Self-Study Hours")
    ax.set_ylabel("Total Score")
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, markerscale=1.5)
    ax.grid(zorder=0)
    fig.tight_layout()
    path = os.path.join(out_dir, "study_vs_score.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def save_correlation_heatmap(df, out_dir: str) -> str:
    _style()
    cols = ["weekly_self_study_hours", "attendance_percentage",
            "class_participation", "total_score"]
    labels = ["Study Hrs", "Attendance", "Participation", "Score"]
    # Compute correlation matrix with NumPy
    data = df[cols].values
    corr = np.corrcoef(data.T)

    fig, ax = plt.subplots(figsize=(6, 5), facecolor=BG)
    cmap = plt.cm.RdYlGn
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr[i, j]
            color = "black" if abs(val) > 0.5 else TEXT
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=10, color=color, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    path = os.path.join(out_dir, "correlation_heatmap.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def save_actual_vs_predicted(y_test, y_pred, out_dir: str) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=BG)
    ax.scatter(y_test, y_pred, alpha=0.4, s=15, color=ACCENT,
               edgecolors="none", zorder=3)
    lo = min(y_test.min(), y_pred.min())
    hi = max(y_test.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], color="#f1c40f",
            linewidth=2, linestyle="--", label="Perfect Prediction", zorder=4)
    ax.set_title("Actual vs Predicted Score", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Actual Score")
    ax.set_ylabel("Predicted Score")
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
    ax.grid(zorder=0)
    fig.tight_layout()
    path = os.path.join(out_dir, "actual_vs_predicted.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def save_feature_importance(feature_names: list, importances: list, out_dir: str) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(7, 3.5), facecolor=BG)
    sorted_idx = np.argsort(importances)[::-1]
    names_sorted = [feature_names[i] for i in sorted_idx]
    imp_sorted   = [importances[i] for i in sorted_idx]
    colors = [ACCENT, "#2ecc71", "#e74c3c"][:len(names_sorted)]
    ax.barh(names_sorted, imp_sorted, color=colors, edgecolor=BG,
            linewidth=1.2, zorder=3)
    ax.set_title("Feature Importance (Random Forest)", fontsize=14,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", zorder=0)
    fig.tight_layout()
    path = os.path.join(out_dir, "feature_importance.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def save_attendance_vs_score(df, out_dir: str) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=BG)
    for grade in sorted(df["grade"].unique()):
        sub = df[df["grade"] == grade]
        ax.scatter(sub["attendance_percentage"], sub["total_score"],
                   c=PALETTE.get(grade, ACCENT), label=grade,
                   alpha=0.55, s=18, edgecolors="none", zorder=3)
    m, b = np.polyfit(df["attendance_percentage"], df["total_score"], 1)
    x_line = np.linspace(df["attendance_percentage"].min(),
                         df["attendance_percentage"].max(), 200)
    ax.plot(x_line, m * x_line + b, color="#f1c40f",
            linewidth=2, linestyle="--", label="Trend", zorder=4)
    ax.set_title("Attendance % vs Total Score", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Attendance Percentage")
    ax.set_ylabel("Total Score")
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, markerscale=1.5)
    ax.grid(zorder=0)
    fig.tight_layout()
    path = os.path.join(out_dir, "attendance_vs_score.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def generate_all(df, grade_dist: dict, reg_bundle: dict,
                 clf_bundle: dict, feature_names: list,
                 out_dir: str = "screenshots") -> dict:
    """Generate all charts and return a dict of {name: filepath}."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    paths["grade_distribution"]  = save_grade_distribution(grade_dist, out_dir)
    paths["score_histogram"]     = save_score_histogram(df, out_dir)
    paths["study_vs_score"]      = save_scatter_study_vs_score(df, out_dir)
    paths["correlation_heatmap"] = save_correlation_heatmap(df, out_dir)
    paths["actual_vs_predicted"] = save_actual_vs_predicted(
        reg_bundle["y_test"], reg_bundle["y_pred"], out_dir)
    paths["feature_importance"]  = save_feature_importance(
        feature_names, clf_bundle["feature_importances"], out_dir)
    paths["attendance_vs_score"] = save_attendance_vs_score(df, out_dir)
    return paths
