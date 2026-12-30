from pathlib import Path
import pandas as pd
from scipy.stats import ks_2samp

root = Path(r"C:\Users\user\fraud_detection_project")
df = pd.read_csv(root / "data" / "transactions.csv")
if "step_hours" in df.columns:
    df = df.sort_values("step_hours").reset_index(drop=True)

ignore_cols = {"is_fraud", "step_hours", "timestamp", "transaction_id"}
features = [c for c in df.select_dtypes(include="number").columns if c not in ignore_cols]

n = len(df)
train_df = df.iloc[: int(n * 0.70)]
test_df = df.iloc[int(n * 0.85) :]

rows = []
for col in features:
    tr = train_df[col].dropna()
    te = test_df[col].dropna()
    stat, p_val = ks_2samp(tr, te)
    rows.append({
        "feature": col,
        "train_mean": round(float(tr.mean()), 4),
        "test_mean": round(float(te.mean()), 4),
        "mean_diff": round(float(te.mean() - tr.mean()), 4),
        "ks_stat": round(float(stat), 4),
        "ks_p_value": round(float(p_val), 6),
    })

out_path = root / "artifacts" / "drift_report.csv"
pd.DataFrame(rows).sort_values("ks_stat", ascending=False).to_csv(out_path, index=False)
print("SAVED TO:", out_path)
