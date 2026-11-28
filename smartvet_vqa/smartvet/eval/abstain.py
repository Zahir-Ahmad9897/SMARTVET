"""Abstention: answer / warn / abstain from MSP, energy and photo quality. Thresholds fit on VAL only."""
import numpy as np

def msp(logits):
    z = logits - logits.max(1, keepdims=True); e = np.exp(z); return (e / e.sum(1, keepdims=True)).max(1)

def energy(logits, T=1.0):
    m = logits.max(1); return -(m + T * np.log(np.exp((logits - m[:, None]) / T).sum(1)))  # lower = more in-dist

def fit_threshold(val_conf, val_correct, target_risk=0.05):
    """Smallest confidence threshold whose selective risk on VAL <= target."""
    order = np.argsort(-val_conf); c = np.asarray(val_correct, float)[order]; conf = val_conf[order]
    risk = 1 - np.cumsum(c) / np.arange(1, len(c) + 1)
    ok = np.where(risk <= target_risk)[0]
    return float(conf[ok.max()]) if len(ok) else float(conf.max() + 1e-6)

def decide(conf, quality_ok, t_answer, t_warn):
    out = np.where(conf >= t_answer, "answer", np.where(conf >= t_warn, "warn", "abstain"))
    return np.where(quality_ok, out, "abstain")

def ood_auroc(in_score, out_score):
    """AUROC for separating in-distribution (higher score) from OOD images."""
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(in_score)), np.zeros(len(out_score))]
    return float(roc_auc_score(y, np.r_[in_score, out_score]))
