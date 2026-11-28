"""Statistics: group bootstrap CI, exact McNemar, Holm correction, risk-coverage / AURC."""
import numpy as np
from scipy.stats import binom

def macro_f1(y, p, n_cls=3):
    f = []
    for c in range(n_cls):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))

def bootstrap_ci(y, p, groups=None, metric=macro_f1, n=2000, seed=0, alpha=0.05):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    g = np.asarray(groups) if groups is not None else np.arange(len(y))
    ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
    vals = []
    for _ in range(n):
        s = np.concatenate([idx[u] for u in rng.choice(ug, len(ug), replace=True)])
        vals.append(metric(y[s], p[s]))
    return metric(y, p), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))

def mcnemar_exact(y, pa, pb):
    a = np.asarray(pa) == np.asarray(y); b = np.asarray(pb) == np.asarray(y)
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b)); n = n01 + n10
    pval = 1.0 if n == 0 else min(1.0, 2 * binom.cdf(min(n01, n10), n, 0.5))
    return {"a_only": n01, "b_only": n10, "p": float(pval)}

def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out

def risk_coverage(correct, confidence):
    """Sorted by confidence (high first). Returns coverage, risk, AURC."""
    order = np.argsort(-np.asarray(confidence)); c = np.asarray(correct, float)[order]
    k = np.arange(1, len(c) + 1)
    risk = 1 - np.cumsum(c) / k; cov = k / len(c)
    return cov, risk, float(np.trapz(risk, cov))
