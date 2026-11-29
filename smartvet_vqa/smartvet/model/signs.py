"""SmartVet-SG perception: frozen encoder -> trainable trunk -> sign queries -> sign states -> class.

Fixes vs nb03: the sign (auxiliary) loss now back-propagates into the trainable trunk and
queries, and the class head reads ONLY the sign outputs (a true bottleneck).
v3 (cls_input="prior"): same as v2 but sign-to-disease weight signs are fixed by the pack (PriorHead).
v2 (cls_input="present"): the head reads only P(present) per sign through a LINEAR layer, so the
visibility / "not assessable" pattern (which encodes the photo view) cannot reach the disease decision,
and every sign-to-disease weight is directly readable. v1 ("present_absent") is kept for ablation.

"""
import torch, torch.nn as nn, torch.nn.functional as F

ENCODERS = {
    "mnv4_m": "mobilenetv4_conv_medium.e500_r256_in1k",
    "mnv4_h": "mobilenetv4_hybrid_medium.ix_e550_r384_in1k",      # 11.1M params, 3.0 GMACs at 384 (HF model card)
    "convnext_t": "convnext_tiny.fb_in1k",
    "effnet_lite0": "efficientnet_lite0.ra_in1k",
    "repvit_m1_1": "repvit_m1_1.dist_450e_in1k",
}

def evidence_mask(pack, classes):
    """C x S matrix of +1 / -1 / 0 from the pack's 'evidence' field (allowed sign-to-disease links)."""
    M = torch.zeros(len(classes), len(pack["signs"]))
    for j, s in enumerate(pack["signs"].values()):
        for c, v in s.get("evidence", {}).items():
            M[classes.index(c), j] = float(v)
    return M

class PriorHead(nn.Module):
    """v3 head: linear on P(present), but each weight's SIGN is fixed by clinical knowledge and
    forbidden links are exactly zero. So 'nodules' can only push towards LSD and against Healthy."""
    def __init__(self, mask):
        super().__init__()
        self.register_buffer("mask", mask.float())
        self.raw = nn.Parameter(torch.full_like(self.mask, 0.5))
        self.bias = nn.Parameter(torch.zeros(self.mask.size(0)))
    @property
    def weight(self): return F.softplus(self.raw) * self.mask
    def forward(self, x): return x @ self.weight.t().to(x.dtype) + self.bias.to(x.dtype)

class SignModel(nn.Module):
    def __init__(self, n_signs, n_classes=3, encoder="mnv4_m", d=512, grid=6, freeze=True, bottleneck=True, cls_input="present", sign_mask=None):
        super().__init__()
        import timm
        self.enc = timm.create_model(ENCODERS.get(encoder, encoder), pretrained=True, features_only=True, out_indices=(-1,))
        c = self.enc.feature_info.channels()[-1]
        if freeze:
            for p in self.enc.parameters(): p.requires_grad_(False)
        self.freeze, self.grid, self.bottleneck, self.cls_input = freeze, grid, bottleneck, cls_input
        self.trunk = nn.Sequential(nn.Linear(c, d), nn.GELU(), nn.LayerNorm(d))
        self.pos = nn.Parameter(torch.zeros(1, grid * grid, d))
        self.queries = nn.Parameter(torch.randn(1, n_signs, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 8, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.sign_head = nn.Linear(d, 3)                     # absent / present / not assessable (shared, per query)
        self.quality_head = nn.Linear(d, 3)                  # good / fair / poor
        if bottleneck and cls_input == "prior":
            self.cls_head = PriorHead(sign_mask)
        elif bottleneck and cls_input == "present":
            self.cls_head = nn.Linear(n_signs, n_classes)
        else:
            cls_in = 2 * n_signs if bottleneck else d
            self.cls_head = nn.Sequential(nn.Linear(cls_in, 128), nn.GELU(), nn.Linear(128, n_classes))

    def tokens(self, x):
        with torch.set_grad_enabled(not self.freeze and self.training):
            f = self.enc(x)[-1]
        f = F.adaptive_avg_pool2d(f, self.grid).flatten(2).transpose(1, 2)
        return self.trunk(f) + self.pos

    def forward(self, x, sign_override=None):
        t = self.tokens(x)
        q, att = self.attn(self.queries.expand(x.size(0), -1, -1), t, t, need_weights=True)
        q = self.norm(q + self.queries)
        sign_logits = self.sign_head(q)                       # B,S,3
        p = sign_logits.softmax(-1)
        if sign_override is not None:                         # intervention test: B,S,3 probabilities
            p = sign_override
        assess = 1 - p[..., 2]
        if not self.bottleneck:
            feat = t.mean(1)
        elif self.cls_input in ("present", "prior"):
            feat = p[..., 1]
        else:
            feat = torch.cat([p[..., 1] * assess, p[..., 0] * assess], -1)
        return {"class_logits": self.cls_head(feat), "sign_logits": sign_logits,
                "quality_logits": self.quality_head(t.mean(1)), "attn": att, "visual_tokens": t}

def loss_fn(out, y_cls, y_sign, y_q=None, w_sign=1.0, w_q=0.2, sign_mask=None):
    l = F.cross_entropy(out["class_logits"], y_cls)
    ls = F.cross_entropy(out["sign_logits"].flatten(0, 1), y_sign.flatten(), reduction="none")
    if sign_mask is not None: ls = ls * sign_mask.flatten().float()
    l = l + w_sign * ls.mean()
    if y_q is not None: l = l + w_q * F.cross_entropy(out["quality_logits"], y_q)
    return l

class CNNBaseline(nn.Module):
    """Plain fine-tuned classifier on the same encoder (the 'CNN + templates' baseline)."""
    def __init__(self, n_classes=3, encoder="mnv4_m"):
        super().__init__()
        import timm
        self.m = timm.create_model(ENCODERS.get(encoder, encoder), pretrained=True, num_classes=n_classes)
    def forward(self, x, **_): return {"class_logits": self.m(x)}
