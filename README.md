# Credit Risk Scoring

An end-to-end credit risk scoring pipeline built to reflect real-world retail credit modeling practice: exploratory analysis, Weight of Evidence (WOE) / Information Value (IV) feature selection, multi-model benchmarking, and conversion of the final model into a points-based credit scorecard.

## Overview

This project implements a complete binary classification workflow for predicting the probability of loan default, along with a fully interpretable scorecard suitable for origination decisions. The notebook is self-contained and runs end-to-end with no external downloads or network access required.

## Key Features

- **Exploratory Data Analysis** — univariate distributions, correlation structure, and default-rate breakdowns across key categorical drivers
- **WOE / IV Feature Selection** — the standard information-value framework used in retail credit risk to screen predictive features
- **Multi-Model Benchmarking** — Logistic Regression, Random Forest, Gradient Boosting, and XGBoost, with hyperparameter tuning via grid search
- **Rigorous Evaluation** — ROC-AUC, Gini coefficient, Kolmogorov–Smirnov (KS) statistic, precision-recall, and confusion matrix analysis
- **Model Interpretability** — global and local feature importance via SHAP
- **Credit Scorecard Construction** — conversion of the logistic regression model into a points-based scorecard (PDO scaling), the standard deliverable format in retail credit scoring
- **Risk Segmentation** — applicant scoring into risk bands with observed default rates per band
- **Model Persistence** — trained models and preprocessing artifacts saved for downstream deployment

## Project Structure

```
.
├── Credit_Risk_Scoring.ipynb   # Main analysis notebook (data embedded, runs standalone)
└── README.md
```

## Methodology

1. **Data Preparation** — cleaning, encoding, and train/test splitting with stratification
2. **Feature Selection** — WOE/IV analysis to identify and retain predictive features
3. **Model Development** — training and tuning of four candidate classifiers
4. **Evaluation** — comparative benchmarking on held-out test data using industry-standard risk metrics
5. **Interpretability** — SHAP-based explanation of model predictions
6. **Scorecard Deployment** — translation of the logistic regression model into a transparent, points-based scorecard with defined risk bands

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
shap
joblib
```

## Usage

Open `Credit_Risk_Scoring.ipynb` in Jupyter and run all cells sequentially. The dataset is embedded directly in the notebook, so no external files or downloads are needed.

```bash
pip install -r requirements.txt
jupyter notebook Credit_Risk_Scoring.ipynb
```

## Results Summary

The tuned gradient-boosted models achieve strong discriminatory power (ROC-AUC in the 0.80–0.82 range), with the logistic regression scorecard providing a fully transparent, regulator-friendly alternative for origination decisions. Applicants are segmented into five risk bands, with default rates decreasing monotonically from the highest- to lowest-risk segment.

## License

This project is provided for educational and portfolio purposes.
