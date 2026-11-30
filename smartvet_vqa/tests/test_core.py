"""Run on Kaggle:  !pytest -q smartvet_vqa/tests"""
import numpy as np, pandas as pd
from PIL import Image
from smartvet.eval.stats import macro_f1, mcnemar_exact, holm, risk_coverage, bootstrap_ci
from smartvet.eval.abstain import fit_threshold
from smartvet.data.signs import silver_signs, PRESENT, NA
from smartvet.data.external import label_from_path
from smartvet.config import load_pack

def test_macro_f1_perfect(): y = np.array([0, 1, 2, 2]); assert macro_f1(y, y) == 1.0
def test_mcnemar_equal(): y = np.zeros(10, int); assert mcnemar_exact(y, y, y)["p"] == 1.0
def test_holm_monotone():
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03}); assert h["a"] <= h["c"] <= h["b"] <= 1
def test_risk_coverage(): cov, risk, aurc = risk_coverage([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]); assert risk[1] == 0 and aurc >= 0
def test_bootstrap_bounds():
    y = np.array([0, 1, 2] * 20); f, lo, hi = bootstrap_ci(y, y, n=50); assert lo <= f <= hi
def test_threshold(): assert fit_threshold(np.array([.9, .8, .1]), np.array([1, 1, 0]), 0.0) == 0.8
def test_external_labels():
    assert label_from_path("Lumpy Skin/img1.jpg") == "LSD" and label_from_path("Normal/x.png") == "Healthy"
    assert label_from_path("FMD_cases/a.jpg") == "FMD" and label_from_path("misc/a.jpg") is None
def test_silver_signs_region_gating():
    pack = load_pack(); names = list(pack["signs"])
    df = pd.DataFrame({"visible_findings": ["raised nodules on the skin"], "region": ["flank"]})
    Y = silver_signs(df, pack)
    assert Y[0, names.index("skin_nodules")] == PRESENT and Y[0, names.index("mouth_erosions")] == NA
def test_dedup_finds_copy(tmp_path):
    from smartvet.data.dedup import find_groups
    a = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype("uint8")
    for n, arr in [("a", a), ("b", a), ("c", 255 - a)]: Image.fromarray(arr).save(tmp_path / f"{n}.png")
    df = pd.DataFrame({"id": list("abc"), "path": [str(tmp_path / f"{n}.png") for n in "abc"]})
    g = find_groups(df).dup_group.tolist(); assert g[0] == g[1] != g[2]

def test_external_nearest_folder_wins():
    assert label_from_path("Lumpy Skin Images Dataset/Normal Skin/a.jpg") == "Healthy"
    assert label_from_path("Lumpy Skin Images Dataset/Lumpy Skin/a.jpg") == "LSD"
def test_prior_head_signs():
    import torch
    from smartvet.model.signs import evidence_mask, PriorHead
    from smartvet.config import CLASSES
    pack = load_pack(); names = list(pack["signs"]); M = evidence_mask(pack, CLASSES)
    W = PriorHead(M).weight
    j = names.index("skin_nodules")
    assert W[CLASSES.index("LSD"), j] > 0 and W[CLASSES.index("Healthy"), j] < 0 and W[CLASSES.index("FMD"), j] == 0

def test_crc_threshold_guarantee():
    from smartvet.eval.safety import crc_threshold
    s = np.arange(1, 100, dtype=float)                       # 99 sick scores
    lam = crc_threshold(s, 0.05)                             # k = floor(0.05*100 - 1) = 4 -> 4 below lam
    assert (s <= lam).sum() == 4 and (4 + 1) / 100 <= 0.05
    assert crc_threshold(s[:10], 0.02) == -np.inf            # too few images for alpha -> never clear

def test_decide_healthy_refer_disease():
    from smartvet.eval.safety import decide
    C = ["FMD", "Healthy", "LSD"]
    L = np.array([[0, 5, 0], [0, 5, 0], [5, 0, 1]], float)
    d = decide(np.array([-1.0, 3.0, 3.0]), 0.0, L, C)
    assert list(d) == ["Healthy", "refer", "FMD"]

def test_logit_sick_and_robust_z():
    from smartvet.eval.safety import logit_sick, RobustZ
    L = np.array([[0.0, 0.0, 0.0]]); assert abs(logit_sick(L, 1)[0] - np.log(2)) < 1e-9
    z = RobustZ(np.array([0, 1, 2, 3, 4.0])); assert z(2.0) == 0

def test_token_sign_model_shapes():
    import torch
    from smartvet.model.heads import TokenSignModel
    from smartvet.model.signs import evidence_mask
    from smartvet.config import CLASSES
    pack = load_pack(); M = evidence_mask(pack, CLASSES)
    for e in (1, 4):
        o = TokenSignModel(32, 36, M.size(1), M, d=64, n_experts=e)(torch.randn(2, 36, 32))
        assert o["class_logits"].shape == (2, 3) and o["sign_logits"].shape == (2, M.size(1), 3) and o["gate_logit"].shape == (2,)

def test_gate_rules_reasons():
    from smartvet.data.clean import gate_rules
    m = pd.DataFrame({"blur": [5, 100, 100, 100], "brightness": [120, 10, 120, 120],
                      "short_side": [500, 500, 500, 500], "text_frac": [0, 0, 0.5, 0]})
    assert list(gate_rules(m, blur_min=20)) == ["blurry", "too dark", "mostly text", ""]

def test_crc_threshold_groups_is_min_over_sources():
    from smartvet.eval.safety import crc_threshold, crc_threshold_groups
    a = np.arange(99.0); g = np.r_[np.zeros(99), np.ones(99)]
    assert crc_threshold_groups(np.r_[a, a + 10], g, 0.05) == crc_threshold(a, 0.05)
    assert crc_threshold_groups(np.r_[a, np.arange(10.0)], np.r_[np.zeros(99), np.ones(10)], 0.02) == -np.inf

def test_head_loss_ignores_missing_sign_labels():
    import torch
    from smartvet.model.heads import TokenSignModel, head_loss
    from smartvet.model.signs import evidence_mask
    from smartvet.config import CLASSES
    pack = load_pack(); M = evidence_mask(pack, CLASSES)
    o = TokenSignModel(32, 36, M.size(1), M, d=64)(torch.randn(2, 36, 32))
    y = torch.tensor([0, 1]); ys = torch.zeros(2, M.size(1), dtype=torch.long)
    full = head_loss(o, y, ys, 1)
    ys[1] = -100                                             # second image has no sign labels
    assert torch.isfinite(head_loss(o, y, ys, 1)) and torch.isfinite(full)
    assert torch.isfinite(head_loss(o, y, torch.full_like(ys, -100), 1))

def test_region_group():
    from smartvet.data.clean import region_group
    assert region_group("face and muzzle") == "mouth"
    assert region_group("zenodo_7779246:FMD_Cattle/FMD_Cattle/1/Diseased foot 25.jpg") == "feet"
    assert region_group("neck/shoulder area") == "body"
    assert region_group("Lumpy Skin Images Dataset/Normal Skin/Normal_Skin_1.png") == "body"
    assert region_group("unknown") == ""

def test_photo_tips():
    from smartvet.data.clean import photo_tips, TIP_TEXT
    m = pd.DataFrame({"animal_box": [1, 0, 0], "animal_frac": [0.05, 0, 0], "animal_px": [900, 0, 0],
                      "black_corners": [0, 3, 0]})
    t = photo_tips(m, ["body", "mouth", "feet"], ["Healthy", "FMD", "refer"])
    assert list(t) == ["move closer|region_body", "rotated", "region_feet"]
    assert all(k in TIP_TEXT for x in t for k in x.split("|") if k)

def test_dedup_names_do_not_depend_on_row_order(tmp_path):
    from smartvet.data.dedup import find_groups
    a = (np.random.default_rng(1).random((64, 64, 3)) * 255).astype("uint8")
    for n, arr in [("a", a), ("b", a), ("c", 255 - a)]: Image.fromarray(arr).save(tmp_path / f"{n}.png")
    df = pd.DataFrame({"id": list("abc"), "path": [str(tmp_path / f"{n}.png") for n in "abc"]})
    g1 = dict(zip(df.id, find_groups(df).dup_group)); r = df.iloc[::-1].reset_index(drop=True)
    g2 = dict(zip(r.id, find_groups(r).dup_group)); assert g1 == g2 and g1["a"] == "g:a"

def test_app_model_matches_two_view_average():
    import torch
    from smartvet.device.export import AppModel
    class Enc(torch.nn.Module):
        def forward(self, x): return x.mean((2, 3))[:, None, :].repeat(1, 4, 1)          # (B, 4 tokens, 3)
    class Head(torch.nn.Module):
        def __init__(self): super().__init__(); self.l = torch.nn.Linear(3, 3)
        def forward(self, t): return {"class_logits": self.l(t[:, 0] * torch.arange(1., 4.)), "gate_logit": t[:, 1, 0]}
    torch.manual_seed(0); enc, h = Enc(), Head(); x = torch.randn(1, 3, 8, 8)
    L, G = AppModel(enc, [h, h])(x)
    a, b = h(enc(x)), h(enc(torch.flip(x, dims=[3])))
    assert L.shape == (1, 2, 3) and G.shape == (1, 2)
    assert torch.allclose(L[:, 0], (a["class_logits"] + b["class_logits"]) / 2)

def test_crop_box_rule():
    from smartvet.data.clean import crop_box
    assert crop_box([], 100, 100) is None                                   # no animal -> whole photo
    assert crop_box([[0, 0, 100, 100]], 100, 100) is None                   # box = whole photo -> no crop
    assert crop_box([[10, 10, 30, 30]], 1000, 1000) is None                 # too small (< 64 px)
    assert crop_box([[100, 100, 300, 400], [250, 150, 500, 450]], 1000, 1000) == (60, 65, 540, 485)   # union + 10% pad

def test_extra_views(tmp_path):
    from PIL import Image
    from smartvet.data.clean import extra_views
    p = tmp_path / "a.jpg"; Image.new("RGB", (200, 100)).save(p)
    v = extra_views(str(p), str(tmp_path / "x"))
    assert len(v) == 5 and Image.open(v[0]).size == (140, 70) and Image.open(v[1]).size == (130, 65)

def test_phone_box_and_views():
    import numpy as np
    from smartvet.data.clean import phone_box, phone_views
    # one cow box on the 320 input of a 640 x 320 photo -> scaled x2 in width, padded 10%
    b = phone_box([[100, 100, 200, 200], [0, 0, 10, 10]], [0.9, 0.9], [21, 1], [21], w=640, h=320)
    assert b == (180, 90, 420, 210)
    assert phone_box([[100, 100, 200, 200]], [0.2], [21], [21], w=640, h=320) is None      # score below 0.3
    a = np.zeros((320, 640, 3), np.uint8)
    c, whole, z = phone_views(a, b)
    assert c.shape == (120, 240, 3) and whole.shape == a.shape and z.shape == (84, 168, 3)
    c2, _, _ = phone_views(a, None)
    assert c2.shape == a.shape
