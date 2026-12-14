import pandas as pd, tldextract

df = pd.read_csv("../data/urls_scored.csv", encoding="utf-8")
df["t0"] = pd.to_datetime(df["t0"], utc=True, errors="coerce")
cutoff = pd.Timestamp("2026-12-10 17:00:00", tz="UTC")

def dom(u):
    e = tldextract.extract(str(u)); return f"{e.domain}.{e.suffix}".lower()

train = pd.read_csv("../data/debiased_train.csv")
train_doms = {dom(u) for u in train[train["label"] == 0]["url"]}

fb = df[(df["cohort"] == "fresh") & (df["label"] == "benign") & (df["t0"] <= cutoff)].copy()
fb["d"] = fb["url"].map(dom)
unseen = fb[~fb["d"].isin(train_doms)]

for src in ["hn", "gdelt"]:
    s = unseen[unseen["source"] == src]
    print(f"{src} unseen-domain (n={len(s)}):")
    for name, col in [("XGBoost", "ml_pred"), ("CNN", "cnn_pred"), ("LR", "lr_pred")]:
        print(f"  {name:8} FP {(s[col] == 1).mean():.2%}")