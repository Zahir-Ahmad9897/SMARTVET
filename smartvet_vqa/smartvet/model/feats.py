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
