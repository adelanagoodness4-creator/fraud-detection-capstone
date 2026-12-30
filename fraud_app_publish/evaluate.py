from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    classification_report,
    f1_score,
    roc_auc_score,
)

root = Path(r"C:\Users\user\fraud_detection_project")
out_dir = root / "artifacts"
out_dir.mkdir(exist_ok=True)

bundle = joblib.load(root / "fraud_model_bundle.joblib")
model = bundle["model"]
threshold = float(bundle.get("threshold", 0.5))
features = bundle["features"]

df = pd.read_csv(root / "data" / "transactions.csv")
if "step_hours" in df.columns:
    df = df.sort_values("step_hours").reset_index(drop=True)

split_idx = int(len(df) * 0.85)
test_df = df.iloc[split_idx:].copy()
y_true = test_df["is_fraud"].astype(int)
y_prob = model.predict_proba(test_df[features])[:, 1]
y_pred = (y_prob >= threshold).astype(int)

pr_auc = average_precision_score(y_true, y_prob)
roc_auc = roc_auc_score(y_true, y_prob)
f1 = f1_score(y_true, y_pred)

(out_dir / "metrics_summary.txt").write_text(
    f"Threshold: {threshold:.4f}\n"
    f"Test PR-AUC: {pr_auc:.4f}\n"
    f"Test ROC-AUC: {roc_auc:.4f}\n"
    f"Test F1: {f1:.4f}\n\n"
    + classification_report(y_true, y_pred, digits=4),
    encoding="utf-8",
)

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax)
fig.tight_layout()
fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=ax)
fig.tight_layout()
fig.savefig(out_dir / "pr_curve.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax)
fig.tight_layout()
fig.savefig(out_dir / "roc_curve.png", dpi=150)
plt.close(fig)

print("SAVED TO:", out_dir)
