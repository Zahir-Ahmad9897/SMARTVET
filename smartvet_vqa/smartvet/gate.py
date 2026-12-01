"""Species gate: which animal is in the photo (open-set), before any disease pack.

Pure numpy, so the notebook, the tests and the exported phone model use the same decision:
  logits P (N, C) from a linear head (or zero-shot text similarity),
  S (N, C) = cosine similarity to the nearest stored example ("centroid") of each class,
  predicted class s = argmax P; accepted only if S[s] >= s_min[s] (close enough to known photos of s),
  otherwise 'unknown'. The route of the label comes from configs/gate/species.json.
Adding a species changes only the config, the photos and the trained head - not this code.
"""
import json
import numpy as np
from .config import PKG_ROOT

def load_gate_config() -> dict:
    with open(PKG_ROOT / "configs" / "gate" / "species.json", encoding="utf-8") as f:
        return json.load(f)

def l2n(x):
    x = np.asarray(x, np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)

def kmeans_cos(X, k, iters=25, seed=0):
    """Spherical k-means on unit vectors. Returns k unit centroids (fewer if X has fewer rows)."""
    X = l2n(X)
    if len(X) <= k: return X.copy()
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        for j in range(k):
            m = X[a == j]
            C[j] = m.mean(0) if len(m) else X[rng.integers(len(X))]
        C = l2n(C)
    return C

def class_centroids(F, y, n_classes, k=16, seed=0):
    """(n_classes, k, d) unit centroids per class; classes with fewer than k photos repeat their centroids
    (so the phone model can take a max over a fixed k). Classes without photos get zeros (never accepted)."""
    F = l2n(F); d = F.shape[1]; out = np.zeros((n_classes, k, d), np.float32)
    for c in range(n_classes):
        X = F[np.asarray(y) == c]
        if len(X) == 0: continue
        C = kmeans_cos(X, k, seed=seed)
        out[c] = C[np.arange(k) % len(C)]
    return out

def centroid_sims(F, C):
    """S (N, n_classes): cosine similarity of each photo to the nearest centroid of each class."""
    return np.einsum("nd,ckd->nck", l2n(F), C).max(-1)

def softmax(z):
    z = np.asarray(z, np.float64); z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def fit_s_min(S, y, classes, target):
    """Per class: the similarity cut-off that keeps (1 - target) of that class's validation photos.
    target = dict class -> false-reject target, with 'default'."""
    out = {}
    for c, name in enumerate(classes):
        s = S[np.asarray(y) == c, c]
        t = target.get(name, target.get("default", 0.05))
        out[name] = float(np.quantile(s, t)) if len(s) else 1.0
    return out

def decide(P, S, classes, s_min):
    """Label per photo: the arg-max class if its similarity passes that class's cut-off, else 'unknown'."""
    k = np.asarray(P).argmax(1); out = []
    for i, c in enumerate(k):
        name = classes[c]
        out.append(name if S[i, c] >= s_min[name] else "unknown")
    return np.array(out, dtype=object)

def route(labels, cfg):
    r = cfg["route"]
    return np.array([r.get(l, "reject_unknown") for l in labels], dtype=object)

def goes_to(routes, pack="cattle"):
    """True where the photo would be sent to that disease pack (with or without a warning)."""
    return np.array([str(x) == f"pack:{pack}" or str(x).startswith(f"pack:{pack}:") for x in routes])

def wilson(k, n, z=1.96):
    """Rate k/n with a 95% Wilson interval (lo, hi)."""
    if n == 0: return (float("nan"), float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))
