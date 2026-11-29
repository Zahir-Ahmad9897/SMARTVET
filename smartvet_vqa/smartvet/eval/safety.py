"""Recall-first decision rule for 07c: 'Healthy' is a certified decision, not a default class.

Each check gives a sickness score (A: signs -> PriorHead, B: direct gate, C: healthy-only normality).
Scores are put on one scale with robust z-scores against HEALTHY images of val_fit, combined by max
(the animal is cleared only if EVERY check looks healthy), and the clearance threshold comes from
conformal risk control on SICK images of val_cal (Angelopoulos et al., 2022, "Conformal Risk Control").
The guarantee (expected miss rate <= alpha) assumes calibration and test images are exchangeable;
it does NOT hold under dataset shift, so external results are the honest number.
"""
import numpy as np

def logit_sick(logits, healthy_idx, T=1.0):
    """log P(any disease) - log P(Healthy) from class logits (no saturation at p = 1)."""
    z = logits / T
    dis = np.delete(z, healthy_idx, axis=1)
    m = dis.max(1, keepdims=True)
    return (m[:, 0] + np.log(np.exp(dis - m).sum(1))) - z[:, healthy_idx]

def fit_temperature(logits, y, grid=np.linspace(0.5, 5, 46)):
    def nll(T):
        z = logits / T; z = z - z.max(1, keepdims=True)
        return -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()
    return float(min(grid, key=nll))

class RobustZ:
    """(x - median) / IQR of a reference set (healthy val_fit images)."""
    def __init__(self, ref):
        ref = np.asarray(ref, float); q1, self.med, q3 = np.percentile(ref, [25, 50, 75])
        self.s = max(q3 - q1, 1e-6)
    def __call__(self, x): return (np.asarray(x, float) - self.med) / self.s

def combine(scores, ref_mask, keys):
    """Max of robust z-scores of the chosen checks. scores: dict key -> array over all images."""
    return np.max(np.stack([RobustZ(scores[k][ref_mask])(scores[k]) for k in keys]), 0)

def crc_threshold(sick_scores, alpha):
    """Largest lam with (n * miss(lam) + 1) / (n + 1) <= alpha, where miss(lam) = mean(score <= lam).
    Returns -inf when n is too small for alpha (then nothing is ever cleared as Healthy)."""
    s = np.sort(np.asarray(sick_scores, float)); n = len(s)
    k = int(np.floor(alpha * (n + 1) - 1))          # sick images allowed at or below lam
    if k < 0: return -np.inf
    if k >= n: return np.inf
    return float(np.nextafter(s[k], -np.inf))

def crc_threshold_groups(sick_scores, groups, alpha):
    """Smallest per-group CRC threshold, so expected miss <= alpha holds inside EVERY group (e.g. photo source).
    A group too small for alpha gives -inf (nothing is cleared as Healthy)."""
    s, g = np.asarray(sick_scores, float), np.asarray(groups)
    if len(s) == 0: return -np.inf
    return min(crc_threshold(s[g == u], alpha) for u in np.unique(g))

def decide(S, lam, logits, classes, healthy="Healthy"):
    """Healthy if S <= lam. Otherwise the top disease, or 'refer' when the sign path itself says Healthy
    (abnormal but no matching sign pattern = possible unknown disease -> vet)."""
    h = classes.index(healthy)
    out = np.full(len(S), "refer", dtype=object)
    out[S <= lam] = healthy
    dis = [i for i in range(len(classes)) if i != h]
    top_dis = np.array(classes, dtype=object)[np.array(dis)[logits[:, dis].argmax(1)]]
    name = (S > lam) & (logits.argmax(1) != h)
    out[name] = top_dis[name]
    return out

def _group_ci(flags, groups, n=2000, seed=0):
    """Group (duplicate-cluster) bootstrap, vectorised: resample groups, rate = sum(flags) / sum(images)."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    s = np.bincount(inv, weights=np.asarray(flags, float)); c = np.bincount(inv).astype(float)
    pick = np.random.default_rng(seed).integers(0, len(c), size=(n, len(c)))
    v = s[pick].sum(1) / c[pick].sum(1)
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))

def safety_report(y, dec, groups, healthy="Healthy"):
    """y, dec: class names, dec may also be 'refer' (vet) or 'retake' (photo rejected).
    miss = sick called Healthy. Always read miss together with refer and retake."""
    y, dec = np.asarray(y, dtype=object), np.asarray(dec, dtype=object)
    sick = y != healthy; r = {"n": int(len(y)), "n_sick": int(sick.sum()), "n_healthy": int((~sick).sum())}
    other = np.isin(dec, [healthy, "refer", "retake"])
    if sick.any():
        miss = dec[sick] == healthy
        r["miss_rate"] = float(miss.mean())
        r["miss_lo"], r["miss_hi"] = _group_ci(miss, np.asarray(groups)[sick])
        ans = dec[sick] != "retake"
        r["miss_rate_accepted_photos"] = float(miss[ans].mean()) if ans.any() else None
        r["sick_referred"] = float((dec[sick] == "refer").mean())
        r["sick_retake"] = float((~ans).mean())
        r["sick_right_disease"] = float((dec[sick] == y[sick]).mean())
        r["sick_wrong_disease"] = float(((dec[sick] != y[sick]) & ~other[sick]).mean())
    if (~sick).any():
        r["healthy_cleared"] = float((dec[~sick] == healthy).mean())
    r["refer_rate"] = float((dec == "refer").mean())
    r["retake_rate"] = float((dec == "retake").mean())
    return r

def false_alarm_at_recall(S, sick, recall=0.98):
    """Share of healthy images NOT cleared when the threshold keeps `recall` of sick images flagged."""
    S, sick = np.asarray(S, float), np.asarray(sick, bool)
    t = np.quantile(S[sick], 1 - recall, method="lower")
    return float((S[~sick] >= t).mean())
