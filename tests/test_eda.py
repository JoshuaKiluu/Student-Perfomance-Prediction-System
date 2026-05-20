import pandas as pd

from src.data.eda import analyze_dataframe, detect_outliers_iqr


def test_analyze_dataframe(sample_df):
    report = analyze_dataframe(sample_df)
    assert report["rows_analyzed"] == len(sample_df)
    assert "grade_distribution" in report
    assert report["data_quality_score"] > 0


def test_detect_outliers_iqr():
    series = pd.Series([1, 2, 2, 3, 100], name="test_col")
    result = detect_outliers_iqr(series)
    assert result["outlier_count"] >= 1
