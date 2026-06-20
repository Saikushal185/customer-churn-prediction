# Customer Churn Prediction

End-to-end machine learning project predicting customer churn on the **IBM Telco Customer Churn** dataset (7,043 customers, 21 features).

## Problem

Churn is expensive: acquiring a new customer costs far more than retaining one. This project identifies customers likely to leave so the business can intervene with targeted retention offers.

## Pipeline

1. **Cleaning** — drop `customerID`, coerce `TotalCharges` to numeric (blank values for new customers filled with 0), collapse `"No internet service"` → `"No"`.
2. **EDA** — churn distribution, numeric feature distributions, churn rate by contract / internet service / payment method / tech support, correlation heatmap. All figures saved to `reports/plots/`.
3. **Encoding** — one-hot encoding with `drop_first=True`; numeric features standard-scaled (scaler fit on the training set only).
4. **Modeling** — Logistic Regression, Random Forest, and XGBoost, each handling class imbalance (`class_weight="balanced"` / `scale_pos_weight`).
5. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC compared in `reports/model_comparison.csv`; ROC curves and per-model feature importance plots in `reports/plots/`.

## Project structure

```
customer-churn-prediction/
├── data/                  # telco_churn.csv
├── notebooks/             # exploratory notebook
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_models.py
│   └── main.py            # runs the whole pipeline
├── models/                # saved .joblib models
├── reports/
│   ├── plots/             # all generated figures
│   └── model_comparison.csv
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python src/main.py
```

## Key insights

- Month-to-month contracts churn at ~43% vs ~3% for two-year contracts.
- Fiber-optic internet customers churn far more than DSL customers.
- Electronic-check payers are the highest-risk payment segment.
- Low tenure and high monthly charges are the strongest numeric churn signals.

## Recent upgrades
- **Probability calibration**: isotonic recalibration + reliability curve; Brier improves 0.158 -> 0.136 (`reports/calibration.csv`, `reports/plots/calibration_curve.png`).
- **Expected-value targeting**: ranks customers by churn-probability x customer value; targeting the top decile beats random by ~$21.7k net (`reports/retention_targeting.csv`) with a campaign profit curve.
