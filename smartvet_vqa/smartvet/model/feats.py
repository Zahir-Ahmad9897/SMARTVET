"""07c encoders: image -> grid x grid tokens, cached once so several encoders can be compared cheaply.

Encoders: MobileNetV4-M (CNN), DINOv2-S/B (ViT, Apache-2.0 timm weights), and a MobileNetV4-M student
distilled from DINOv2-B on UNLABELLED internal train images only (no val / test / external images).
Input sizes are chosen so the patch grid divides by 6 (ONNX cannot export uneven adaptive pooling):
MobileNetV4 384 px -> 12x12 -> 6x6, DINOv2 252 px -> 18x18 -> 6x6.
"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from .signs import ENCODERS
from .data import transforms

DINO = {"dinov2_s": "vit_small_patch14_dinov2.lvd142m", "dinov2_b": "vit_base_patch14_dinov2.lvd142m"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

class TokenEncoder(nn.Module):
    """Image -> (B, grid*grid, C). CNN: last feature map. ViT: patch tokens (prefix tokens dropped)."""
    def __init__(self, name, grid=6, size=None, proj_dim=None, pretrained=True):
        super().__init__()
        import timm
        self.vit = name in DINO
        if self.vit:
            self.m = timm.create_model(DINO[name], pretrained=pretrained, img_size=size or 252, num_classes=0)
            c = self.m.num_features
        else:
            self.m = timm.create_model(ENCODERS.get(name, name), pretrained=pretrained, features_only=True, out_indices=(-1,))
            c = self.m.feature_info.channels()[-1]
        self.proj = nn.Conv2d(c, proj_dim, 1) if proj_dim else None
        self.grid, self.dim = grid, proj_dim or c

    def forward(self, x):
        if self.vit:
            t = self.m.forward_features(x)[:, self.m.num_prefix_tokens:]
            h = int(round(t.size(1) ** 0.5))
            f = t.transpose(1, 2).reshape(t.size(0), -1, h, h)
        else:
            f = self.m(x)[-1]
        if self.proj is not None:
            f = self.proj(f)
        return F.adaptive_avg_pool2d(f, self.grid).flatten(2).transpose(1, 2)

class PathDS(Dataset):
    def __init__(self, paths, tf): self.paths, self.tf = list(paths), tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(Image.open(self.paths[i]).convert("RGB"))

@torch.no_grad()
def extract_tokens(enc, paths, size, bs=64, workers=4, desc="tokens"):
    """Returns fp16 CPU tensor (N, 2 views [original, h-flip], T, C). The flip view = augmentation and TTA."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc.to(dev).eval()
    dl = DataLoader(PathDS(paths, transforms(size)), batch_size=bs, num_workers=workers, pin_memory=True)
    out = []
    for x in tqdm(dl, desc=desc):
        x = x.to(dev, non_blocking=True)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            t = torch.stack([enc(x), enc(torch.flip(x, dims=[3]))], 1)
        out.append(t.half().cpu())
    return torch.cat(out)

class RotDS(Dataset):
    """Each item = the image at several rotations (black fill, like the rotated copies in the data) + its mirror."""
    def __init__(self, paths, angles, tf): self.paths, self.angles, self.tf = list(paths), list(angles), tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB"); im.thumbnail((320, 320))
        views = [im.rotate(a, expand=True) for a in self.angles] + [im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
        return torch.stack([self.tf(v) for v in views])

@torch.no_grad()
def rotation_embeddings(vit, paths, size=252, angles=tuple(range(0, 360, 30)), bs=16, workers=4):
    """Global (CLS) embeddings of a ViT TokenEncoder for each image at 12 rotations + mirror, L2-normalised.
    Returns fp16 CPU tensor (N, views, D); view 0 = the upright image. Used for rotation-aware duplicate search."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vit.to(dev).eval(); out = []
    for x in tqdm(DataLoader(RotDS(paths, angles, transforms(size)), batch_size=bs, num_workers=workers),
                  desc="rotation embeddings"):
        b, v = x.shape[:2]
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            e = vit.m(x.flatten(0, 1).to(dev, non_blocking=True))
        out.append(F.normalize(e.float(), dim=-1).view(b, v, -1).half().cpu())
    return torch.cat(out)

@torch.no_grad()
def rotation_similarity(EMB, chunk=256):
    """(N, N) float32 from rotation_embeddings: best cosine match between any rotated / mirrored view of one image and
    the upright other image, made symmetric. Diagonal = -1."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E = EMB.to(dev).float(); E0 = E[:, 0]; N = len(E); S = np.empty((N, N), np.float32)
    for i in range(0, N, chunk):
        S[i:i + chunk] = torch.einsum("avd,nd->avn", E[i:i + chunk], E0).amax(1).cpu().numpy()
    S = np.maximum(S, S.T); np.fill_diagonal(S, -1)
    return S

class IdxDS(Dataset):
    def __init__(self, paths, idx, tf): self.paths, self.idx, self.tf = list(paths), list(idx), tf
    def __len__(self): return len(self.idx)
    def __getitem__(self, k):
        i = int(self.idx[k]); return self.tf(Image.open(self.paths[i]).convert("RGB")), i

def finetune(enc, head, paths, y, S, idx_tr, idx_va, healthy_idx, size=384, frac=0.25, epochs=10, bs=32, lr=1e-3,
             enc_lr=1e-4, prior_mult=10.0, w_sign=3.0, patience=4, seed=42, workers=4, log=print):
    """Partial fine-tuning: the LAST `frac` of encoder weights (by count) + projection + head are trained;
    BatchNorm statistics stay frozen (encoder in eval mode, small batches). Image augmentation, early stopping on
    val macro-F1, best weights restored. y, S: numpy arrays over all images (S = -100 where no sign label)."""
    import copy, random, torchvision.transforms as T
    from .heads import head_loss
    from ..eval.stats import macro_f1
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = "cuda"; enc.to(dev); head.to(dev)
    for p in enc.parameters(): p.requires_grad_(False)
    ps = list(enc.m.parameters()); total = sum(p.numel() for p in ps); n_enc, train_p = 0, []
    for p in reversed(ps):
        if n_enc >= frac * total: break
        p.requires_grad_(True); train_p.append(p); n_enc += p.numel()
    if enc.proj is not None:
        for p in enc.proj.parameters(): p.requires_grad_(True); train_p.append(p)
    pid = {id(p) for p in head.cls_head.parameters()}
    opt = torch.optim.AdamW([{"params": train_p, "lr": enc_lr},
                             {"params": [p for p in head.parameters() if id(p) not in pid], "lr": lr},
                             {"params": list(head.cls_head.parameters()), "lr": lr * prior_mult, "weight_decay": 0.0}],
                            weight_decay=0.05)
    tf = T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1)), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2),
                    T.ToTensor(), T.Normalize(MEAN, STD)])
    dl = DataLoader(IdxDS(paths, idx_tr, tf), batch_size=bs, shuffle=True, num_workers=workers, drop_last=True,
                    pin_memory=True)
    dv = DataLoader(IdxDS(paths, idx_va, transforms(size)), batch_size=64, num_workers=workers)
    yt, St = torch.as_tensor(np.asarray(y)).long(), torch.as_tensor(np.asarray(S)).long()
    steps, warm = epochs * len(dl), len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, k / steps))))
    scaler = torch.amp.GradScaler("cuda")
    best, bad, state, ep = -1.0, 0, None, 0
    for ep in range(epochs):
        enc.eval(); head.train()
        for x, i in tqdm(dl, desc=f"fine-tune ep{ep + 1}/{epochs}", leave=False):
            with torch.autocast(dev, dtype=torch.float16):
                out = head(enc(x.to(dev, non_blocking=True)))
            out = {k: v.float() for k, v in out.items()}
            loss = head_loss(out, yt[i].to(dev), St[i].to(dev), healthy_idx, w_sign=w_sign)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_p + list(head.parameters()), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
        head.eval(); P = []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
            for x, _ in dv: P.append(head(enc(x.to(dev)))["class_logits"].float().argmax(1).cpu())
        f1 = macro_f1(yt[torch.as_tensor(np.asarray(idx_va))].numpy(), torch.cat(P).numpy())
        if f1 > best: best, bad, state = f1, 0, (copy.deepcopy(enc.state_dict()), copy.deepcopy(head.state_dict()))
        else: bad += 1
        if bad >= patience: break
    enc.load_state_dict(state[0]); head.load_state_dict(state[1])
    for p in enc.parameters(): p.requires_grad_(False)
    log(f"  fine-tune: best val macro-F1 {best:.4f} (stopped at epoch {ep + 1}), trained encoder params {n_enc / 1e6:.2f}M")
    return enc.eval(), head.eval(), {"val_f1": best, "epochs_run": ep + 1, "trained_encoder_params_M": n_enc / 1e6}

def distill(student, teacher, paths, size_s=384, size_t=252, epochs=30, bs=32, lr=1e-3, backbone_lr=2e-4,
            seed=42, workers=4, log=print):
    """Feature distillation: student tokens match teacher tokens (cosine, per token + global mean).
    Same augmented image to both; teacher sees it resized to its own input size."""
    import random, torchvision.transforms as T
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = "cuda"
    student.to(dev).train(); teacher.to(dev).eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    tf = T.Compose([T.RandomResizedCrop(size_s, scale=(0.4, 1)), T.RandomHorizontalFlip(),
                    T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.ToTensor(), T.Normalize(MEAN, STD)])
    dl = DataLoader(PathDS(paths, tf), batch_size=bs, shuffle=True, num_workers=workers, drop_last=True, pin_memory=True)
    opt = torch.optim.AdamW([{"params": student.m.parameters(), "lr": backbone_lr},
                             {"params": student.proj.parameters(), "lr": lr}], weight_decay=0.05)
    total, warm = epochs * len(dl), 2 * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, k / total))))
    scaler = torch.amp.GradScaler("cuda")
    hist = []
    for ep in range(epochs):
        tot = 0.0
        for x in tqdm(dl, desc=f"distill ep{ep + 1}/{epochs}", leave=False):
            x = x.to(dev, non_blocking=True)
            with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
                t = teacher(F.interpolate(x, size=size_t, mode="bilinear", align_corners=False, antialias=True)).float()
            with torch.autocast(dev, dtype=torch.float16):
                s = student(x).float()
            loss = (1 - F.cosine_similarity(s, t, dim=-1)).mean() + (1 - F.cosine_similarity(s.mean(1), t.mean(1), dim=-1)).mean()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
        hist.append(tot / len(dl)); log(f"distill ep{ep + 1} loss={hist[-1]:.4f}")
    return student.eval(), hist
