import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

st.set_page_config(page_title="Fraud Detection & SHAP Monitor", layout="wide")
st.title("AI Financial Fraud Detection Prototype")

bundle = joblib.load("fraud_app_publish/fraud_model_bundle.joblib")
model = bundle["model"]
features = bundle["features"]
default_threshold = float(bundle.get("threshold", 0.5))
background = bundle["background"]

df = pd.read_csv("fraud_app_publish/data/transactions.csv")
with st.sidebar:
    st.header("Decision Threshold")
    threshold = st.slider("Fraud probability cutoff", 0.05, 0.95, round(default_threshold, 2), 0.01)

    st.header("Score a Transaction")
    hour_of_day = st.slider("Hour of day", 0, 23, 2)
    amount = st.number_input("Amount", min_value=1.0, value=450.0, step=10.0)
    device_trust = st.slider("Device trust score", 0.0, 1.0, 0.25, 0.01)
    tx_freq_24h = st.slider("Transactions in last 24h", 0, 20, 6)
    dist_from_home_km = st.number_input("Distance from home (km)", min_value=0.0, value=85.0, step=5.0)
    channel_is_mobile = st.selectbox("Channel", options=[1, 0], format_func=lambda x: "Mobile" if x == 1 else "Web/Card")

row = pd.DataFrame([{
    "hour_of_day": hour_of_day,
    "amount": amount,
    "device_trust": device_trust,
    "tx_freq_24h": tx_freq_24h,
    "dist_from_home_km": dist_from_home_km,
    "channel_is_mobile": channel_is_mobile,
}])[features]

prob = float(model.predict_proba(row)[0, 1])
pred = int(prob >= threshold)

col1, col2, col3 = st.columns(3)
col1.metric("Fraud Probability", f"{prob:.2%}")
col2.metric("Decision", "FLAGGED (Fraud)" if pred == 1 else "APPROVED (Legit)")
col3.metric("Active Threshold", f"{threshold:.2f}")

st.subheader("SHAP Explanation for This Transaction")
explainer = shap.TreeExplainer(model)
shap_vals = explainer(row)

fig, ax = plt.subplots(figsize=(8, 3.5))
shap.plots.waterfall(shap_vals[0], max_display=6, show=False)
st.pyplot(fig, clear_figure=True)

st.subheader("Chronological Drift & Test Metrics")
split_idx = int(len(df) * 0.85)
test_df = df.iloc[split_idx:].copy()
test_prob = model.predict_proba(test_df[features])[:, 1]
test_pred = (test_prob >= threshold).astype(int)

m1, m2, m3 = st.columns(3)
m1.metric("Test PR-AUC", f"{average_precision_score(test_df['is_fraud'], test_prob):.4f}")
m2.metric("Test ROC-AUC", f"{roc_auc_score(test_df['is_fraud'], test_prob):.4f}")
m3.metric("Test F1 (@ slider)", f"{f1_score(test_df['is_fraud'], test_pred):.4f}")

drift_summary = (
    df.assign(time_window=pd.cut(df["step_hours"], bins=[0, 180, 360, 540, 720]))
    .groupby("time_window", observed=False)["is_fraud"]
    .mean()
    .mul(100)
)
drift_summary.index = drift_summary.index.astype(str)
st.bar_chart(drift_summary)
