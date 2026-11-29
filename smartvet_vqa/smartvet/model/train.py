"""Training + evaluation loop (Kaggle T4). Records seed, config and per-image predictions."""
import json, time, numpy as np, torch
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from .signs import loss_fn
from .data import ImgDS, transforms

def set_seed(s):
    import random; random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def _loader(df, classes, signs, train, size, bs, control=None):
    return DataLoader(ImgDS(df, classes, signs, transforms(size, train), control), batch_size=bs,
                      shuffle=train, num_workers=2 if train else 0, pin_memory=True, drop_last=train)

def fit(model, tr, va, classes, s_tr=None, s_va=None, epochs=15, lr=3e-4, size=320, bs=32, seed=42, log=print, w_sign=1.0):
    set_seed(seed); dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * max(1, len(tr) // bs))
    dl = _loader(tr, classes, s_tr, True, size, bs); best, best_state = -1, None
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    for ep in range(epochs):
        model.train(); t0 = time.time()
        for x, y, s, q in tqdm(dl, desc=f"{type(model).__name__} seed{seed} ep{ep+1}/{epochs}", leave=False):
            x, y, s, q = x.to(dev), y.to(dev), s.to(dev), q.to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                out = model(x)
                loss = loss_fn(out, y, s, q, w_sign=w_sign) if "sign_logits" in out else torch.nn.functional.cross_entropy(out["class_logits"], y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        r = predict(model, va, classes, s_va, size)
        f1 = r["macro_f1"]; log(f"ep{ep} loss={loss.item():.3f} val_f1={f1:.4f} {time.time()-t0:.0f}s")
        if f1 > best: best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); return model

@torch.no_grad()
def predict(model, df, classes, signs=None, size=320, control=None, sign_override_fn=None, bs=64):
    from ..eval.stats import macro_f1
    dev = next(model.parameters()).device; model.eval()
    L, S, Y = [], [], []
    for x, y, s, q in tqdm(_loader(df, classes, signs, False, size, bs, control), desc=f"predict {len(df)} imgs", leave=False):
        x = x.to(dev)
        ov = sign_override_fn(x.size(0), dev) if sign_override_fn else None
        out = model(x, sign_override=ov) if ov is not None else model(x)
        L.append(out["class_logits"].float().cpu().numpy()); Y.append(y.numpy())
        if "sign_logits" in out: S.append(out["sign_logits"].float().softmax(-1).cpu().numpy())
    L, Y = np.concatenate(L), np.concatenate(Y); P = L.argmax(1)
    return {"logits": L, "y": Y, "pred": P, "signs": np.concatenate(S) if S else None,
            "acc": float((P == Y).mean()), "macro_f1": macro_f1(Y, P, len(classes))}
