"""Shortcut baselines: if these score high, the benchmark rewards non-disease cues.

view/region one-hot, 4x4 and 8x8 thumbnails, colour histogram, permuted-label control.
All are logistic regressions trained on train, scored on test.  CPU only.
"""
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from .stats import macro_f1, bootstrap_ci

def _thumb(path, s):
    return np.asarray(Image.open(path).convert("RGB").resize((s, s), Image.BILINEAR), np.float32).ravel() / 255

def _hist(path, bins=8):
    a = np.asarray(Image.open(path).convert("RGB").resize((128, 128)))
    h, _ = np.histogramdd(a.reshape(-1, 3), bins=(bins,) * 3, range=((0, 256),) * 3)
    return (h.ravel() / h.sum()).astype(np.float32)

def features(df, kind):
    if kind == "region": return df[["region"]].astype(str).values
    if kind == "thumb4": return np.stack([_thumb(p, 4) for p in df.path])
    if kind == "thumb8": return np.stack([_thumb(p, 8) for p in df.path])
    if kind == "colour_hist": return np.stack([_hist(p) for p in df.path])
    raise ValueError(kind)

def run_shortcuts(train: pd.DataFrame, tests: dict, classes, seed=42) -> pd.DataFrame:
    cmap = {c: i for i, c in enumerate(classes)}
    ytr = train.disease.map(cmap).values; rows = []
    for kind in ["region", "thumb4", "thumb8", "colour_hist", "permuted_thumb8"]:
        base = kind.replace("permuted_", "")
        if base == "region" and (train.region.astype(str) == "unknown").all(): continue
        enc = OneHotEncoder(handle_unknown="ignore") if base == "region" else StandardScaler()
        clf = make_pipeline(enc, LogisticRegression(max_iter=3000, C=1.0))
        y = np.random.default_rng(seed).permutation(ytr) if kind.startswith("permuted") else ytr
        clf.fit(features(train, base), y)
        for tname, te in tests.items():
            if base == "region" and (te.region.astype(str) == "unknown").all(): continue
            yt = te.disease.map(cmap).values; pr = clf.predict(features(te, base))
            f, lo, hi = bootstrap_ci(yt, pr, te.get("dup_group"))
            rows.append({"baseline": kind, "test": tname, "n": len(te), "acc": float((pr == yt).mean()),
                         "macro_f1": f, "f1_lo": lo, "f1_hi": hi})
    return pd.DataFrame(rows)
