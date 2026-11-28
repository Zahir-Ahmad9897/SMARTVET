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
