#!/usr/bin/env python
"""Generate placeholder screenshot PNGs for README portfolio."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCREENSHOTS = ROOT / "screenshots"


def draw_placeholder(title: str, subtitle: str, filename: str, accent: str = "#2563eb"):
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    ax.add_patch(mpatches.FancyBboxPatch((0.5, 0.5), 9, 5, boxstyle="round,pad=0.08", fc="#334155", ec=accent, lw=2))
    ax.text(5, 4.2, title, ha="center", va="center", fontsize=22, color="white", fontweight="bold")
    ax.text(5, 3.0, subtitle, ha="center", va="center", fontsize=12, color="#94a3b8")
    ax.text(5, 1.5, "Student Performance Prediction System", ha="center", va="center", fontsize=10, color="#64748b")

    for i, h in enumerate([4.8, 3.8, 2.8]):
        ax.add_patch(mpatches.Rectangle((1.2, h), 7.6 - i * 0.3, 0.5, fc=accent, alpha=0.15 + i * 0.1))

    out = SCREENSHOTS / filename
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Created {out}")


def main():
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    draw_placeholder("Dashboard Overview", "EDA charts · grade distribution · engagement metrics", "dashboard_home.png", "#2563eb")
    draw_placeholder("Grade Prediction", "Live inference · probability bars · feature sliders", "predictions_page.png", "#7c3aed")
    draw_placeholder("FastAPI Documentation", "OpenAPI · /predict · /metrics · /health", "api_docs.png", "#059669")


if __name__ == "__main__":
    main()
