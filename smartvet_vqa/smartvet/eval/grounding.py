"""Grounding controls: does the prediction depend on the image and on the signs?

grey / pixel-shuffled images should collapse to chance; sign intervention (flip one sign to
present / absent with everything else fixed) should move the class in the expected direction.
"""
import numpy as np, torch
from ..model.train import predict

def image_controls(model, df, classes, signs, size=320):
    rows = []
    for ctrl in [None, "grey", "shuffle"]:
        r = predict(model, df, classes, signs, size, control=ctrl)
        rows.append({"control": ctrl or "normal", "acc": r["acc"], "macro_f1": r["macro_f1"]})
    return rows

def sign_intervention(model, df, classes, sign_names, size=320):
    """For each sign, set it to PRESENT on all images (others: absent) and record class distribution."""
    S = len(sign_names); out = {}
    for j, n in enumerate(sign_names):
        def ov(b, dev, j=j):
            p = torch.zeros(b, S, 3, device=dev); p[..., 0] = 1; p[:, j] = torch.tensor([0., 1., 0.], device=dev); return p
        r = predict(model, df, classes, None, size, sign_override_fn=ov)
        out[n] = {c: float((r["pred"] == i).mean()) for i, c in enumerate(classes)}
    return out

def sign_metrics(sign_probs, y_sign, sign_names):
    """Per-sign accuracy on assessable entries vs (silver or vet) labels."""
    pred = sign_probs.argmax(-1); res = {}
    for j, n in enumerate(sign_names):
        m = y_sign[:, j] != 2
        res[n] = {"n_assessable": int(m.sum()), "acc": float((pred[m, j] == y_sign[m, j]).mean()) if m.any() else None,
                  "present_rate": float((y_sign[:, j] == 1).mean())}
    return res

def sign_to_class_weights(model, sign_names, classes):
    """For the linear present-only head: weight of each sign for each disease (readable explanation)."""
    import pandas as pd
    W = model.cls_head.weight.detach().cpu().numpy()          # C x S
    return pd.DataFrame(W.T, index=sign_names, columns=classes).round(3)

def sign_intervention_v2(model, classes, sign_names):
    """Directly probe the class head: all signs absent, then one sign present at a time."""
    import torch
    S = len(sign_names); dev = next(model.parameters()).device; rows = {}
    base = torch.zeros(1, S, 3, device=dev); base[..., 0] = 1
    with torch.no_grad():
        def cls(p):
            feat = p[..., 1] if getattr(model, "cls_input", "") in ("present", "prior") else \
                torch.cat([p[..., 1] * (1 - p[..., 2]), p[..., 0] * (1 - p[..., 2])], -1)
            return model.cls_head(feat).softmax(-1)[0].cpu().numpy()
        rows["(all absent)"] = dict(zip(classes, cls(base).round(3)))
        for j, n in enumerate(sign_names):
            p = base.clone(); p[0, j] = torch.tensor([0., 1., 0.], device=dev)
            rows[n] = dict(zip(classes, cls(p).round(3)))
    return rows
