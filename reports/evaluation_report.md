# Model Evaluation Report

| Metric | Value |
|--------|-------|
| Accuracy | 0.6905 |
| F1 (macro) | 0.5783 |
| F1 (weighted) | 0.7033 |
| CV F1 macro (mean ± std) | 0.4774 ± 0.0155 |
| Rows evaluated | 20,000 |

## Per-Class Metrics

| Grade | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| A | 0.915 | 0.769 | 0.836 | 11,005 |
| B | 0.504 | 0.633 | 0.561 | 5,163 |
| C | 0.523 | 0.509 | 0.516 | 2,857 |
| D | 0.449 | 0.613 | 0.518 | 856 |
| F | 0.314 | 0.866 | 0.461 | 119 |

## Classification Report

```
              precision    recall  f1-score   support

           A       0.92      0.77      0.84     11005
           B       0.50      0.63      0.56      5163
           C       0.52      0.51      0.52      2857
           D       0.45      0.61      0.52       856
           F       0.31      0.87      0.46       119

    accuracy                           0.69     20000
   macro avg       0.54      0.68      0.58     20000
weighted avg       0.73      0.69      0.70     20000

```