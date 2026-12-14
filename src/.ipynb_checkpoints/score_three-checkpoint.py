import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import torch
torch.backends.mps.is_available = lambda: False   # force CPU — reliable for batch scoring

import pandas as pd, numpy as np, joblib, tldextract
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from features import build_feature_frame
from score import score_urls

def p(*a): return os.path.join(ROOT, *a)

# 1. train debiased logistic-regression baseline
tr = pd.read_csv(p("data", "debiased_train.csv"))
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
lr.fit(build_feature_frame(tr["url"]), tr["label"])
joblib.dump(lr, p("models", "lr_debiased.joblib"))

# 2. thresholds (~1% FP on debiased_test benign)
vb = pd.read_csv(p("data", "debiased_test.csv")).query("label == 0")["url"].tolist()
vp = score_urls(vb)
lr_vb = lr.predict_proba(build_feature_frame(vb))[:, 1]
xgb_thr = float(np.quantile(vp["xgb_prob"], 0.99))
cnn_thr = float(np.quantile(vp["cnn_prob"], 0.99))
lr_thr  = float(np.quantile(lr_vb, 0.99))
print(f"THRESHOLDS  XGBoost={xgb_thr:.4f}  CNN={cnn_thr:.4f}  LR={lr_thr:.4f}")

# 3. score all fresh rows with three models
df = pd.read_csv(p("data", "urls.csv"), encoding="utf-8")
fresh = df["cohort"] == "fresh"
furls = df.loc[fresh, "url"].tolist()
fp = score_urls(furls)
lr_fp = lr.predict_proba(build_feature_frame(furls))[:, 1]
for c in ["ml_score","ml_pred","cnn_score","cnn_pred","lr_score","lr_pred"]:
    df[c] = np.nan
df.loc[fresh, "ml_score"]  = fp["xgb_prob"].round(4).values
df.loc[fresh, "cnn_score"] = fp["cnn_prob"].round(4).values
df.loc[fresh, "lr_score"]  = lr_fp.round(4)
df.loc[fresh, "ml_pred"]   = (fp["xgb_prob"].values >= xgb_thr).astype(int)
df.loc[fresh, "cnn_pred"]  = (fp["cnn_prob"].values >= cnn_thr).astype(int)
df.loc[fresh, "lr_pred"]   = (lr_fp >= lr_thr).astype(int)
for c in ["ml_pred","cnn_pred","lr_pred"]:
    df[c] = df[c].astype("Int64")
df.to_csv(p("data", "urls_scored.csv"), index=False)
print("saved data/urls_scored.csv")

# 4. 3-model comparison
def dom(u): e = tldextract.extract(str(u)); return f"{e.domain}.{e.suffix}".lower()
tr_doms = {dom(u) for u in tr.query("label==0")["url"]}
frr = df[fresh]; ph = frr["label"]=="phish"; leg = frr["label"]=="benign"
gd = leg & (frr["source"]=="gdelt") & (~frr["url"].map(dom).isin(tr_doms))
for name, pred in [("XGBoost","ml_pred"),("CNN","cnn_pred"),("LR","lr_pred")]:
    print(f"{name:8} recall {(frr.loc[ph,pred]==1).mean():.1%}  "
          f"FP(all legit) {(frr.loc[leg,pred]==1).mean():.2%}  "
          f"FP(GDELT unseen) {(frr.loc[gd,pred]==1).mean():.2%}")