"""Phone model of the species gate (notebook 07i). Same maths as smartvet/gate.py:
image (1,3,px,px) normalised -> logits (1,C) and sims (1,C) = cosine to the nearest centroid (head) or to the class text (zero-shot).
Lives in the package (not the notebook) so torch.load works in the export subprocess."""
import torch

class GateModel(torch.nn.Module):
    def __init__(self, feat, kind, W=None, b=None, C=None, Tt=None):
        super().__init__(); self.feat, self.kind = feat, kind
        if kind == "head":
            self.register_buffer("W", torch.as_tensor(W).float()); self.register_buffer("b", torch.as_tensor(b).float())
            self.register_buffer("C", torch.as_tensor(C).float())
        else:
            self.register_buffer("Tt", torch.as_tensor(Tt).float())

    def forward(self, x):
        f = self.feat(x).float(); f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        if self.kind == "head":
            return f @ self.W.T + self.b, torch.einsum("bd,ckd->bck", f, self.C).amax(-1)
        s = f @ self.Tt.T
        return 100 * s, s
