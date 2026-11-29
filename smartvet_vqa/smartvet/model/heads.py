"""07c heads that run on CACHED encoder tokens (N, views, T, C).

TokenSignModel = the v3 sign bottleneck (sign queries -> sign states -> PriorHead) without the encoder, plus
  path B: a direct sick-vs-healthy gate on the pooled tokens, and
  optional n_experts > 1: region-routed expert sign heads (soft mixture of experts at head level only).
Normality (path C): healthy-only patch memory bank (PatchCore-style nearest neighbour), no disease labels used.
"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .signs import PriorHead

class TokenSignModel(nn.Module):
    def __init__(self, c, n_tokens, n_signs, sign_mask, d=256, drop=0.1, n_experts=1):
        super().__init__()
        self.trunk = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, d), nn.GELU(), nn.Dropout(drop), nn.LayerNorm(d))
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))
        self.queries = nn.Parameter(torch.randn(1, n_signs, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 8, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.n_experts = n_experts
        self.sign_head = nn.Linear(d, 3 * n_experts)              # absent / present / not assessable
        self.router = nn.Linear(d, n_experts) if n_experts > 1 else None
        self.cls_head = PriorHead(sign_mask)                       # reads only P(present)
        self.gate = nn.Linear(d, 1)                                # path B: sick vs healthy

    def forward(self, tok):
        t = self.trunk(tok.float()) + self.pos
        g = t.mean(1)
        q, _ = self.attn(self.queries.expand(tok.size(0), -1, -1), t, t)
        q = self.norm(q + self.queries)
        s = self.sign_head(q)
        out = {}
        if self.router is not None:
            r = self.router(g)
            s = s.view(*s.shape[:2], self.n_experts, 3).softmax(-1)
            s = (s * r.softmax(-1)[:, None, :, None]).sum(2).clamp_min(1e-6).log()   # log of mixed probabilities
            out["route_logits"] = r
        p = s.softmax(-1)
        out.update(class_logits=self.cls_head(p[..., 1]), sign_logits=s, gate_logit=self.gate(g).squeeze(-1))
        return out

def head_loss(out, y, ys, healthy_idx, w_sign=3.0, w_gate=1.0, smooth=0.05, y_route=None, w_route=0.2):
    l = F.cross_entropy(out["class_logits"], y, label_smoothing=smooth)
    yf = ys.flatten()                                              # sign label -100 = no sign label (external images)
    l = l + w_sign * F.cross_entropy(out["sign_logits"].flatten(0, 1), yf, ignore_index=-100,
                                     reduction="sum") / (yf >= 0).sum().clamp_min(1)
    l = l + w_gate * F.binary_cross_entropy_with_logits(out["gate_logit"], (y != healthy_idx).float())
    if y_route is not None and "route_logits" in out:
        m = y_route >= 0
        if m.any(): l = l + w_route * F.cross_entropy(out["route_logits"][m], y_route[m])
    return l

@torch.no_grad()
def predict_heads(m, X, idx, bs=256):
    """TTA = mean over the cached views. Returns class logits, gate logit, sign probabilities."""
    m.eval(); L, G, S = [], [], []
    for i in range(0, len(idx), bs):
        ib = torch.as_tensor(np.asarray(idx[i:i + bs]), device=X.device)
        l = g = s = 0
        for v in range(X.size(1)):
            o = m(X[ib, v])
            l = l + o["class_logits"] / X.size(1); g = g + o["gate_logit"] / X.size(1)
            s = s + o["sign_logits"].softmax(-1) / X.size(1)
        L.append(l.float().cpu()); G.append(g.float().cpu()); S.append(s.float().cpu())
    return {"logits": torch.cat(L).numpy(), "gate": torch.cat(G).numpy(), "signs": torch.cat(S).numpy()}

def train_heads(make, X, y, S, idx_tr, idx_va, healthy_idx, route=None, epochs=80, lr=1e-3, bs=64, seed=42,
                patience=12, w_sign=3.0, prior_mult=10.0, tok_drop=0.1, log=None):
    """AdamW + warmup/cosine, PriorHead at 10x LR (v3 weights barely moved in 07b), token dropout,
    label smoothing, grad clipping, early stopping on val macro-F1 with patience, best state restored."""
    import random
    from ..eval.stats import macro_f1
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = X.device; m = make().to(dev)
    pid = {id(p) for p in m.cls_head.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if id(p) not in pid], "lr": lr},
                             {"params": list(m.cls_head.parameters()), "lr": lr * prior_mult, "weight_decay": 0.0}],
                            weight_decay=0.05)
    n = len(idx_tr); spe = max(1, n // bs); total, warm = epochs * spe, 3 * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, k / total))))
    itr = torch.as_tensor(np.asarray(idx_tr), device=dev)
    y_np = y.cpu().numpy(); best, best_state, bad, ep_best = -1.0, None, 0, 0
    for ep in range(epochs):
        m.train(); perm = itr[torch.randperm(n, device=dev)]
        for b in range(spe):
            ib = perm[b * bs:(b + 1) * bs]
            xb = X[ib, torch.randint(0, X.size(1), (len(ib),), device=dev)]
            if tok_drop: xb = xb * (torch.rand(xb.shape[:2], device=dev) > tok_drop).unsqueeze(-1).to(xb.dtype)
            loss = head_loss(m(xb), y[ib], S[ib], healthy_idx, w_sign=w_sign,
                             y_route=None if route is None else route[ib])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        f1 = macro_f1(y_np[idx_va], predict_heads(m, X, idx_va)["logits"].argmax(1))
        if f1 > best: best, bad, ep_best, best_state = f1, 0, ep, {k: v.detach().clone() for k, v in m.state_dict().items()}
        else: bad += 1
        if bad >= patience: break
    m.load_state_dict(best_state)
    if log: log(f"  best val macro-F1 {best:.4f} at epoch {ep_best + 1} (stopped at {ep + 1})")
    return m, {"val_f1": best, "best_epoch": ep_best + 1, "epochs_run": ep + 1}

@torch.no_grad()
def patch_bank(tok, n_keep=10000, seed=0):
    """Healthy-only memory bank: normalised tokens from healthy TRAIN images, random subsample of n_keep."""
    b = F.normalize(tok.flatten(0, 2).float(), dim=-1)
    if len(b) > n_keep:
        b = b[torch.randperm(len(b), generator=torch.Generator().manual_seed(seed))[:n_keep].to(b.device)]
    return b.half()

@torch.no_grad()
def normality_score(tok, bank, chunk=64, reduce="max"):
    """Per image: max (or mean) over tokens of (1 - cosine to nearest bank token), mean over views.
    Healthy bank + max = check C (any patch abnormal). All-cattle bank + mean = 'does this look like cattle at all'."""
    out = []
    for i in range(0, len(tok), chunk):
        q = F.normalize(tok[i:i + chunk].float(), dim=-1).half()
        sim = (q.flatten(0, 2) @ bank.t()).amax(-1).view(q.shape[:3]).float()
        d = 1 - sim
        out.append((d.amax(-1) if reduce == "max" else d.mean(-1)).mean(-1).cpu())
    return torch.cat(out).numpy()
