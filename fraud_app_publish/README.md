# Financial Fraud Detection Capstone Prototype

## Overview
XGBoost fraud detection prototype with SHAP explanations, chronological splitting (70/15/15), and a Streamlit dashboard for threshold tuning, metrics, and drift monitoring.

## Key Files
- train.py - Training pipeline (fraud_model_bundle.joblib)
- app.py - Streamlit UI (localhost:8501)
- evaluate.py - Exports confusion matrix, PR curve, ROC curve, and metrics_summary.txt into artifacts/
- drift_check.py - Exports feature-level KS drift report into artifacts/drift_report.csv
- requirements.txt - Locked virtual environment packages

## Run Commands
cd C:\Users\user\fraud_detection_project
.\.venv\Scripts\python.exe -m streamlit run app.py

## Recorded Test Snapshot
- Test PR-AUC: 0.2528
- Test ROC-AUC: 0.7361
- Test F1: 0.3001
