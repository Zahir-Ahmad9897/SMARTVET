"""Classification metrics for the evaluation paper (notebook 08). numpy / scipy only.

full_metrics gives every number reported for one test set: accuracy, balanced accuracy, macro-F1, per-class
precision / recall / F1, MCC, kappa, AUROC, calibration (ECE, Brier, NLL) and the two safety numbers
(sick animals called Healthy, healthy animals cleared).
"""
import numpy as np

def confusion(y, p, n_cls=3):
    m = np.zeros((n_cls, n_cls), int)
    np.add.at(m, (np.asarray(y, int), np.asarray(p, int)), 1)
    return m

def auroc(pos, score):
    """Binary AUROC by ranks (ties get the mean rank). nan when one class is missing."""
    from scipy.stats import rankdata
    pos = np.asarray(pos, bool); n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0: return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def ece(prob, y, bins=15):
    """Expected calibration error of the top-class confidence."""
    prob = np.asarray(prob, float); y = np.asarray(y, int)
    conf, ok = prob.max(1), prob.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)

def full_metrics(y, prob, classes, healthy="Healthy"):
    """y: class index per image. prob: (n, n_cls) probabilities. Returns a flat dict (nan where not defined)."""
    y = np.asarray(y, int); prob = np.asarray(prob, np.float64); k = len(classes); h = classes.index(healthy)
    prob = prob / np.clip(prob.sum(1, keepdims=True), 1e-12, None)
    p = prob.argmax(1); cm = confusion(y, p, k); n = len(y); nan = float("nan")
    out = {"n": n, "acc": float((p == y).mean()) if n else nan}
    rec, f1 = [], []
    for c, name in enumerate(classes):
        tp, sup, pp = cm[c, c], cm[c].sum(), cm[:, c].sum()
        r = tp / sup if sup else nan; q = tp / pp if pp else nan
        f = 0.0 if tp == 0 else 2 * tp / (sup + pp)
        out.update({f"n_{name}": int(sup), f"recall_{name}": float(r), f"precision_{name}": float(q), f"f1_{name}": float(f)})
        rec.append(r); f1.append(f)
    present = [c for c in range(k) if cm[c].sum() > 0]
    out["balanced_acc"] = float(np.mean([rec[c] for c in present])) if present else nan
    out["macro_f1"] = float(np.mean(f1))                                   # absent classes count as 0 (same as stats.macro_f1)
    out["macro_f1_present"] = float(np.mean([f1[c] for c in present])) if present else nan
    t, q, s, cc = cm.sum(1).astype(float), cm.sum(0).astype(float), float(n), float(np.trace(cm))
    den = np.sqrt((s * s - (q * q).sum()) * (s * s - (t * t).sum()))
    out["mcc"] = float((cc * s - (q * t).sum()) / den) if den > 0 else nan
    pe = (q * t).sum() / (s * s) if s else nan
    out["kappa"] = float((cc / s - pe) / (1 - pe)) if s and pe < 1 else nan
    sick = y != h
    out["n_sick"] = int(sick.sum())
    out["miss_rate"] = float((p[sick] == h).mean()) if sick.any() else nan          # sick called Healthy
    out["sick_recall"] = 1 - out["miss_rate"] if sick.any() else nan
    out["healthy_cleared"] = float((p[~sick] == h).mean()) if (~sick).any() else nan
    out["sick_right_disease"] = float((p[sick] == y[sick]).mean()) if sick.any() else nan
    out["auroc_sick"] = auroc(sick, 1 - prob[:, h])
    a = [auroc(y == c, prob[:, c]) for c in present]
    out["auroc_macro"] = float(np.mean(a)) if len(present) > 1 else nan
    py = np.clip(prob[np.arange(n), y], 1e-7, 1) if n else np.array([])
    out["nll"] = float(-np.log(py).mean()) if n else nan
    out["brier"] = float(((prob - np.eye(k)[y]) ** 2).sum(1).mean()) if n else nan
    out["ece"] = ece(prob, y) if n else nan
    out["confidence"] = float(prob.max(1).mean()) if n else nan
    return out

def paired_boot_diff(a, b=None, groups=None, n=2000, seed=0, alpha=0.05):
    """Mean(a) - mean(b) on the SAME images with a bootstrap CI that resamples duplicate groups.
    a, b: per-image scores (0/1 correct, or the share of seeds that were correct). b=None gives the CI of mean(a)."""
    a = np.asarray(a, float); d = a - (0 if b is None else np.asarray(b, float))
    if len(d) == 0: return float("nan"), float("nan"), float("nan")
    g = np.arange(len(d)) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
    sums, cnt = np.bincount(g, d), np.bincount(g).astype(float); G = len(sums)
    rng = np.random.default_rng(seed); vals = np.empty(n)
    for s in range(0, n, 200):                                             # blocks keep memory small
        ix = rng.integers(0, G, (min(200, n - s), G))
        vals[s:s + len(ix)] = sums[ix].sum(1) / cnt[ix].sum(1)
    return float(d.mean()), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
