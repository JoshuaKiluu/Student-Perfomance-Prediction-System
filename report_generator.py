"""
report_generator.py
-------------------
Builds a self-contained, dark-themed HTML dashboard report.
Embeds all charts as base64 so the file is fully portable.
"""

import base64
import os
import numpy as np
from datetime import datetime


def _img_b64(path: str) -> str:
    """Read an image file and return a base64 data-URI."""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def build_html_report(
    df, stats: dict, grade_dist: dict,
    reg_bundle: dict, clf_bundle: dict,
    feature_names: list, chart_paths: dict,
    sample_students: list, out_path: str,
) -> None:
    reg_metrics = reg_bundle["metrics"]["linear_regression"]
    clf_metrics = clf_bundle["metrics"]["random_forest"]

    # ── Embed charts ──────────────────────────────────────────────────────────
    imgs = {name: _img_b64(path) for name, path in chart_paths.items()}

    # ── Sample predictions HTML rows ──────────────────────────────────────────
    from modules.model_trainer import predict_student
    pred_rows = ""
    for label, sh, att, par in sample_students:
        r = predict_student(sh, att, par, reg_bundle, clf_bundle)
        grade_cls = {"A": "grade-a", "B": "grade-b", "C": "grade-c",
                     "D": "grade-d", "F": "grade-f"}.get(r["predicted_grade"], "")
        pred_rows += f"""
        <tr>
          <td>{label}</td>
          <td>{sh}</td><td>{att}%</td><td>{par}</td>
          <td>{r['predicted_score']:.1f}</td>
          <td><span class="grade-badge {grade_cls}">{r['predicted_grade']}</span></td>
        </tr>"""

    # ── Stats cards ───────────────────────────────────────────────────────────
    stat_cards = ""
    labels = {"weekly_self_study_hours": "Study Hours",
              "attendance_percentage":   "Attendance %",
              "class_participation":     "Participation",
              "total_score":             "Total Score"}
    for col, s in stats.items():
        stat_cards += f"""
        <div class="stat-card">
          <div class="stat-label">{labels.get(col, col)}</div>
          <div class="stat-main">{s['mean']:.1f}</div>
          <div class="stat-sub">mean</div>
          <div class="stat-row">
            <span>σ {s['std']:.1f}</span>
            <span>min {s['min']:.1f}</span>
            <span>max {s['max']:.1f}</span>
          </div>
        </div>"""

    # ── Grade dist bars ───────────────────────────────────────────────────────
    total = sum(grade_dist.values())
    grade_bars = ""
    for g, cnt in grade_dist.items():
        pct = cnt / total * 100 if total else 0
        color = {"A": "#2ecc71","B": "#3498db","C": "#f39c12",
                 "D": "#e67e22","F": "#e74c3c"}.get(g, "#6c63ff")
        grade_bars += f"""
        <div class="gd-row">
          <span class="gd-label">{g}</span>
          <div class="gd-bar-wrap">
            <div class="gd-bar" style="width:{pct:.1f}%;background:{color}"></div>
          </div>
          <span class="gd-count">{cnt} ({pct:.1f}%)</span>
        </div>"""

    # ── Feature importance rows ───────────────────────────────────────────────
    fi_rows = ""
    for name, imp in zip(feature_names, clf_bundle["feature_importances"]):
        pct = imp * 100
        fi_rows += f"""
        <div class="fi-row">
          <span class="fi-label">{name}</span>
          <div class="fi-bar-wrap">
            <div class="fi-bar" style="width:{pct:.1f}%"></div>
          </div>
          <span class="fi-val">{imp:.4f}</span>
        </div>"""

    now = datetime.now().strftime("%d %B %Y  %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Student Performance & Prediction System — SMA 390</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Outfit:wght@300;400;600;700;800&display=swap');

  :root {{
    --bg:     #0a0d16;
    --card:   #131825;
    --card2:  #1a2035;
    --border: #252d45;
    --accent: #6c63ff;
    --green:  #2ecc71;
    --blue:   #3498db;
    --gold:   #f1c40f;
    --red:    #e74c3c;
    --text:   #e0e5f0;
    --muted:  #7a8399;
    --mono:   'Space Mono', monospace;
    --sans:   'Outfit', sans-serif;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 15px;
    line-height: 1.6;
  }}

  /* ── Header ── */
  header {{
    background: linear-gradient(135deg, #0d1220 0%, #1a1040 50%, #0d1220 100%);
    border-bottom: 1px solid var(--border);
    padding: 40px 48px 36px;
    position: relative;
    overflow: hidden;
  }}
  header::before {{
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(ellipse at 70% 50%, rgba(108,99,255,0.12) 0%, transparent 60%);
    pointer-events: none;
  }}
  .header-tag {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--accent);
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 10px;
  }}
  header h1 {{
    font-size: clamp(24px, 4vw, 40px);
    font-weight: 800;
    background: linear-gradient(90deg, #fff 0%, var(--accent) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.15;
    margin-bottom: 10px;
  }}
  .header-meta {{
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
    margin-top: 12px;
  }}
  .header-meta span {{ color: var(--green); }}

  /* ── Layout ── */
  main {{ max-width: 1280px; margin: 0 auto; padding: 40px 32px 80px; }}

  section {{ margin-bottom: 56px; }}
  .section-title {{
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .section-title::after {{
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }}

  /* ── Cards ── */
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px 28px;
  }}
  .card-title {{
    font-size: 13px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 16px;
  }}

  /* ── Stat cards grid ── */
  .stats-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 16px;
  }}
  .stat-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
  }}
  .stat-card::before {{
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, var(--accent), var(--green));
  }}
  .stat-label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; }}
  .stat-main  {{ font-size: 36px; font-weight: 800; color: #fff; margin: 6px 0 2px; line-height: 1; }}
  .stat-sub   {{ font-size: 11px; color: var(--accent); margin-bottom: 10px; }}
  .stat-row   {{ display: flex; gap: 12px; font-family: var(--mono); font-size: 11px; color: var(--muted); }}

  /* ── Metric hero row ── */
  .metric-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
  .metric-box {{
    background: var(--card2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 20px;
    text-align: center;
  }}
  .metric-val {{ font-size: 28px; font-weight: 800; color: var(--green); font-family: var(--mono); }}
  .metric-lbl {{ font-size: 11px; color: var(--muted); margin-top: 4px; text-transform: uppercase; letter-spacing: 1px; }}

  /* ── Charts grid ── */
  .charts-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 20px;
  }}
  .chart-box {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }}
  .chart-box img {{ width: 100%; display: block; }}
  .chart-caption {{
    padding: 10px 16px;
    font-size: 12px;
    color: var(--muted);
    font-family: var(--mono);
    border-top: 1px solid var(--border);
  }}

  /* ── Grade distribution ── */
  .gd-row     {{ display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }}
  .gd-label   {{ font-family: var(--mono); font-weight: 700; width: 20px; }}
  .gd-bar-wrap{{ flex: 1; height: 18px; background: var(--card2); border-radius: 4px; overflow: hidden; }}
  .gd-bar     {{ height: 100%; border-radius: 4px; transition: width 0.6s ease; }}
  .gd-count   {{ font-family: var(--mono); font-size: 12px; color: var(--muted); min-width: 110px; text-align: right; }}

  /* ── Feature importance ── */
  .fi-row     {{ display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }}
  .fi-label   {{ font-family: var(--mono); font-size: 12px; width: 220px; color: var(--text); }}
  .fi-bar-wrap{{ flex: 1; height: 16px; background: var(--card2); border-radius: 4px; overflow: hidden; }}
  .fi-bar     {{ height: 100%; background: linear-gradient(90deg, var(--accent), var(--green)); border-radius: 4px; }}
  .fi-val     {{ font-family: var(--mono); font-size: 12px; color: var(--muted); width: 60px; text-align: right; }}

  /* ── Table ── */
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th {{
    background: var(--card2);
    color: var(--muted);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1px;
    padding: 12px 16px;
    text-align: left;
    border-bottom: 1px solid var(--border);
  }}
  td {{ padding: 12px 16px; border-bottom: 1px solid var(--border); }}
  tr:hover td {{ background: var(--card2); }}
  .grade-badge {{
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-family: var(--mono);
    font-weight: 700;
    font-size: 13px;
  }}
  .grade-a {{ background: rgba(46,204,113,0.18); color: #2ecc71; }}
  .grade-b {{ background: rgba(52,152,219,0.18); color: #3498db; }}
  .grade-c {{ background: rgba(243,156,18,0.18);  color: #f39c12; }}
  .grade-d {{ background: rgba(230,126,34,0.18);  color: #e67e22; }}
  .grade-f {{ background: rgba(231,76,60,0.18);   color: #e74c3c; }}

  /* ── Coeff table ── */
  .coeff-table {{ font-family: var(--mono); font-size: 13px; width: 100%; border-collapse: collapse; }}
  .coeff-table td {{ padding: 8px 12px; border-bottom: 1px solid var(--border); }}
  .coeff-table td:last-child {{ color: var(--green); font-weight: 700; }}

  /* ── Two col layout ── */
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  @media (max-width: 800px) {{ .two-col, .charts-grid {{ grid-template-columns: 1fr; }} }}

  /* ── Footer ── */
  footer {{
    text-align: center;
    padding: 32px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    border-top: 1px solid var(--border);
  }}
  footer span {{ color: var(--accent); }}
</style>
</head>
<body>

<header>
  <div class="header-tag">SMA 390 · Scientific Computing · Group Project</div>
  <h1>Student Performance<br>&amp; Prediction System</h1>
  <div class="header-meta">
    Generated: <span>{now}</span> &nbsp;│&nbsp;
    Dataset: <span>{len(df):,} students</span> &nbsp;│&nbsp;
    Features: <span>{", ".join(feature_names)}</span>
  </div>
</header>

<main>

  <!-- ── Overview metrics ── -->
  <section>
    <div class="section-title">Model Performance Overview</div>
    <div class="metric-row">
      <div class="metric-box">
        <div class="metric-val">{reg_metrics['r2']:.3f}</div>
        <div class="metric-lbl">R² Score (Regression)</div>
      </div>
      <div class="metric-box">
        <div class="metric-val">{reg_metrics['rmse']:.2f}</div>
        <div class="metric-lbl">RMSE (Score Prediction)</div>
      </div>
      <div class="metric-box">
        <div class="metric-val">{reg_metrics['mae']:.2f}</div>
        <div class="metric-lbl">MAE (Score Prediction)</div>
      </div>
      <div class="metric-box">
        <div class="metric-val">{clf_metrics['accuracy']:.1%}</div>
        <div class="metric-lbl">Grade Classification Accuracy</div>
      </div>
      <div class="metric-box">
        <div class="metric-val">{len(df):,}</div>
        <div class="metric-lbl">Students Analysed</div>
      </div>
    </div>
  </section>

  <!-- ── Descriptive stats ── -->
  <section>
    <div class="section-title">Descriptive Statistics</div>
    <div class="stats-grid">
      {stat_cards}
    </div>
  </section>

  <!-- ── Grade distribution + feature importance ── -->
  <section>
    <div class="section-title">Distribution & Feature Analysis</div>
    <div class="two-col">
      <div class="card">
        <div class="card-title">Grade Distribution</div>
        {grade_bars}
      </div>
      <div class="card">
        <div class="card-title">Feature Importance (Random Forest)</div>
        {fi_rows}
      </div>
    </div>
  </section>

  <!-- ── Charts ── -->
  <section>
    <div class="section-title">Data Visualisations</div>
    <div class="charts-grid">
      <div class="chart-box">
        <img src="{imgs.get('score_histogram','')}" alt="Score Distribution">
        <div class="chart-caption">score_histogram.png — Total score frequency distribution</div>
      </div>
      <div class="chart-box">
        <img src="{imgs.get('grade_distribution','')}" alt="Grade Distribution">
        <div class="chart-caption">grade_distribution.png — Student grade counts</div>
      </div>
      <div class="chart-box">
        <img src="{imgs.get('study_vs_score','')}" alt="Study vs Score">
        <div class="chart-caption">study_vs_score.png — Study hours vs total score scatter</div>
      </div>
      <div class="chart-box">
        <img src="{imgs.get('attendance_vs_score','')}" alt="Attendance vs Score">
        <div class="chart-caption">attendance_vs_score.png — Attendance % vs total score scatter</div>
      </div>
      <div class="chart-box">
        <img src="{imgs.get('correlation_heatmap','')}" alt="Correlation Heatmap">
        <div class="chart-caption">correlation_heatmap.png — NumPy correlation matrix</div>
      </div>
      <div class="chart-box">
        <img src="{imgs.get('actual_vs_predicted','')}" alt="Actual vs Predicted">
        <div class="chart-caption">actual_vs_predicted.png — Regression model fit</div>
      </div>
      <div class="chart-box">
        <img src="{imgs.get('feature_importance','')}" alt="Feature Importance">
        <div class="chart-caption">feature_importance.png — Random forest feature importances</div>
      </div>
    </div>
  </section>

  <!-- ── Regression model detail ── -->
  <section>
    <div class="section-title">Regression Model — Equation & Coefficients</div>
    <div class="card">
      <div class="card-title">Linear Regression: score = β₀ + β₁·study_hrs + β₂·attendance + β₃·participation</div>
      <table class="coeff-table">
        <tr><td>Intercept (β₀)</td><td>{reg_bundle['intercept']:.4f}</td></tr>
        {"".join(f"<tr><td>{n}</td><td>{c:.4f}</td></tr>" for n, c in zip(feature_names, reg_bundle['coefficients']))}
      </table>
      <br>
      <div class="card-title">Cross-Validation (5-fold)</div>
      <table class="coeff-table">
        <tr><td>CV R² Mean</td><td>{reg_metrics['cv_r2_mean']:.4f}</td></tr>
        <tr><td>CV R² Std</td><td>{reg_metrics['cv_r2_std']:.4f}</td></tr>
      </table>
    </div>
  </section>

  <!-- ── Sample predictions ── -->
  <section>
    <div class="section-title">Sample Predictions</div>
    <div class="card">
      <table>
        <thead>
          <tr>
            <th>Student Profile</th><th>Study Hrs</th><th>Attendance</th>
            <th>Participation</th><th>Pred. Score</th><th>Pred. Grade</th>
          </tr>
        </thead>
        <tbody>{pred_rows}</tbody>
      </table>
    </div>
  </section>

</main>

<footer>
  <span>SMA 390 Scientific Computing</span> · Student Performance &amp; Prediction System ·
  Dr. Bernard Ondara · {datetime.now().year}
</footer>

</body>
</html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
