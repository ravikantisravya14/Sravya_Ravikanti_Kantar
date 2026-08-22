# Kantar Fraud Detection Take-Home Assessment

**Candidate:** Sravya Ravikanti

## Overview
This submission covers the two tasks in the Kantar Data Science Fraud Detection assignment:

1. Find the unusual registration period with a high concentration of fraud and discuss how a similar event could be detected without fraud labels.
2. Build and evaluate a binary fraud classifier using `is_fraud` as the target.

The analysis is contained in one Jupyter notebook, with generated plots saved in the `outputs/` folder.

## Repository Structure
```text
Sravya_Ravikanti_Kantar_Assessment/
├── README.md
├── requirements.txt
├── analysis_report.md
├── data/
│   └── dataset_20260430.csv
├── notebooks/
│   └── kantar_fraud_analysis.ipynb
└── outputs/
    ├── registration_volume.png
    ├── fraud_rate_timeline.png
    ├── anomaly_zoom.png
    ├── precision_recall_curve.png
    ├── roc_curve.png
    ├── confusion_matrix.png
    └── feature_importance.png
```

## Environment Setup

### Windows PowerShell
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data
I have used this dataset for my assignment `dataset_20260430.csv.xlsx` inside the `data/` folder.

## Running the Analysis
From the project root:

```bash
jupyter notebook notebooks/kantar_fraud_analysis.ipynb
```

Then run all cells from top to bottom.

## Key Findings
- The clearest anomalous period is **11 January 2025, 01:00–04:00**.
- That period contains **728 registrations**, including **514 fraud cases**, for a **70.6% fraud rate**.
- Outside that period, the fraud rate is about **4.0%**.
- Registration-volume monitoring and Isolation Forest both identify the same period without using the fraud label.
- Logistic Regression and Random Forest were compared for classification. Logistic Regression was selected for this exercise because it gives strong performance, is easy to explain, and performs slightly better in the future-time check.

## Notes
- `user_id` is treated only as an identifier and is not used for prediction.
- The classification threshold is chosen using validation data for demonstration. A production threshold should be based on the business cost of missed fraud versus false positives.
- Feature relationships in this analysis are predictive associations, not causal conclusions.
