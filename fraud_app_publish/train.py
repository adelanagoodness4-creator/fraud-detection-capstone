import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from xgboost import XGBClassifier

rng = np.random.default_rng(42)
n = 40000

step_hours = np.sort(rng.integers(0, 720, size=n))
hour_of_day = step_hours % 24
amount = np.exp(rng.normal(3.6, 1.15, size=n)).round(2)
device_trust = rng.beta(5, 2, size=n)
tx_freq_24h = rng.poisson(2.2, size=n)
dist_from_home_km = np.exp(rng.normal(1.8, 1.2, size=n)).round(2)
channel_is_mobile = rng.integers(0, 2, size=n)

drift_boost = np.where(step_hours > 540, 0.55, 0.0)
logits = (
    -2.9
    + 0.25 * np.log1p(amount)
    - 3.8 * device_trust
    + 0.35 * tx_freq_24h
    + 0.32 * np.log1p(dist_from_home_km)
    + np.where((hour_of_day <= 4) | (hour_of_day >= 23), 0.9, -0.2)
    + drift_boost
)
probs = 1 / (1 + np.exp(-logits))
is_fraud = rng.binomial(1, probs)

df = pd.DataFrame({
    "step_hours": step_hours,
    "hour_of_day": hour_of_day,
    "amount": amount,
    "device_trust": device_trust,
    "tx_freq_24h": tx_freq_24h,
    "dist_from_home_km": dist_from_home_km,
    "channel_is_mobile": channel_is_mobile,
    "is_fraud": is_fraud,
})
df.to_csv("data/transactions.csv", index=False)

features = [
    "hour_of_day",
    "amount",
    "device_trust",
    "tx_freq_24h",
    "dist_from_home_km",
    "channel_is_mobile",
]
X = df[features]
y = df["is_fraud"]

# Chronological 70 / 15 / 15 split (train / val for threshold / test)
n_train = int(len(df) * 0.70)
n_val = int(len(df) * 0.85)
X_train, y_train = X.iloc[:n_train], y.iloc[:n_train]
X_val, y_val = X.iloc[n_train:n_val], y.iloc[n_train:n_val]
X_test, y_test = X.iloc[n_val:], y.iloc[n_val:]

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
scale_pos_weight = neg / max(pos, 1)

model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

val_prob = model.predict_proba(X_val)[:, 1]
prec, rec, thresh = precision_recall_curve(y_val, val_prob)
f1_scores = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
best_threshold = float(thresh[int(np.argmax(f1_scores))]) if len(thresh) else 0.5

test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= best_threshold).astype(int)

print(f"Fraud rate (train/val/test): {y_train.mean():.4%} / {y_val.mean():.4%} / {y_test.mean():.4%}")
print(f"Best threshold (from val): {best_threshold:.4f}")
print(f"PR-AUC : {average_precision_score(y_test, test_prob):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, test_prob):.4f}")
print(f"F1 (tuned): {f1_score(y_test, test_pred):.4f}")
print(classification_report(y_test, test_pred, digits=4))

explainer = shap.TreeExplainer(model)
sample_X = X_test.sample(min(500, len(X_test)), random_state=42)
shap_values = explainer.shap_values(sample_X)
mean_abs_shap = np.abs(shap_values).mean(axis=0)
ranking = sorted(zip(features, mean_abs_shap), key=lambda t: t[1], reverse=True)
print("Top SHAP features (mean |SHAP|):")
for name, val in ranking:
    print(f"  {name}: {val:.4f}")

joblib.dump({
    "model": model,
    "features": features,
    "threshold": best_threshold,
    "background": X_train.sample(min(300, len(X_train)), random_state=42),
}, "fraud_model_bundle.joblib")
print("Updated data/transactions.csv and fraud_model_bundle.joblib")
