# src/score.py
import os, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from features import build_feature_frame

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _p(rel): return os.path.join(ROOT, rel)

# CNN architecture — must match training
class CharCNN(nn.Module):
    def __init__(self, vocab, emb=32):
        super().__init__()
        self.emb   = nn.Embedding(vocab, emb, padding_idx=0)
        self.conv1 = nn.Conv1d(emb, 128, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(128, 128, kernel_size=5, padding=2)
        self.pool  = nn.AdaptiveMaxPool1d(1)
        self.fc1   = nn.Linear(128, 64)
        self.drop  = nn.Dropout(0.3)
        self.fc2   = nn.Linear(64, 1)
    def forward(self, x):
        x = self.emb(x).transpose(1, 2)
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        x = self.drop(torch.relu(self.fc1(x)))
        return self.fc2(x).squeeze(-1)

def _load_cnn(model_path, meta_path, device):
    with open(meta_path) as f:
        meta = json.load(f)
    chars, maxlen, vocab = meta["chars"], meta["maxlen"], meta["vocab"]
    char2idx = {c: i + 2 for i, c in enumerate(chars)}
    model = CharCNN(vocab).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    def encode(url):
        url = str(url)[:maxlen]
        idx = [char2idx.get(c, 1) for c in url]
        return idx + [0] * (maxlen - len(idx))
    return model, encode

def score_urls(urls,
               xgb_path=_p("models/xgb_debiased.joblib"),
               cnn_path=_p("models/char_cnn_debiased.pt"),
               cnn_meta=_p("models/char_cnn_meta.json")):
    urls = [str(u) for u in urls]
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # XGBoost
    xgb = joblib.load(xgb_path)
    xgb_p = xgb.predict_proba(build_feature_frame(urls))[:, 1]

    # CNN (batched)
    cnn, encode = _load_cnn(cnn_path, cnn_meta, device)
    probs = []
    with torch.no_grad():
        for i in range(0, len(urls), 1024):
            chunk = np.array([encode(u) for u in urls[i:i+1024]], dtype=np.int64)
            probs.append(torch.sigmoid(cnn(torch.tensor(chunk).to(device))).cpu().numpy())
    cnn_p = np.concatenate(probs) if probs else np.array([])

    out = pd.DataFrame({"url": urls,
                        "xgb_prob": xgb_p.round(4),
                        "cnn_prob": cnn_p.round(4)})
    out["xgb_pred"] = (out["xgb_prob"] >= 0.5).astype(int)
    out["cnn_pred"] = (out["cnn_prob"] >= 0.5).astype(int)
    out["agree"]    = out["xgb_pred"] == out["cnn_pred"]
    return out

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("infile", help="CSV with a 'url' column")
    ap.add_argument("-o", "--out", default="scored.csv")
    args = ap.parse_args()
    df = pd.read_csv(args.infile)
    res = score_urls(df["url"].tolist())
    if "label" in df.columns:
        res["label"] = df["label"].values   # carry truth through for evaluation
    res.to_csv(args.out, index=False)
    print(f"scored {len(res)} urls -> {args.out}")
    print(res.head())