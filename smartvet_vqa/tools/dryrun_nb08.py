"""Dry run of notebook 08 on a computer without GPU: runs the real code of cells 4-11 on made-up images.

    python tools/dryrun_nb08.py [work folder] [--resume]

Needs torch (CPU is enough), timm, imagehash, scikit-learn, matplotlib. Takes a few minutes. Nothing is downloaded or uploaded:
cells 1-3 (Kaggle setup, Hugging Face, datasets) are replaced by made-up photos, the embedding model by a stand-in,
and the models start from random weights at 64 px. It checks that the cells run and the files appear, not the numbers.
"""
import json, os, re, shutil, sys, tempfile, time, glob, subprocess
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from tqdm.auto import tqdm

ROOT = str(Path(__file__).resolve().parents[1]); sys.path.insert(0, ROOT)
os.environ["PYTHONPATH"] = ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")
ARGS = [a for a in sys.argv[1:] if a != "--resume"]
BASE = Path(ARGS[0] if ARGS else tempfile.mkdtemp(prefix="nb08_dry_"))
if "--resume" not in sys.argv: shutil.rmtree(BASE, ignore_errors=True)        # --resume: second session on the same folder
from smartvet.config import CLASSES
from smartvet.eval import leak, audit

# ---- stand-ins for cells 1-3 -------------------------------------------------------------------------------------
TAG = "dry"; MODELS = ["efficientnet_b0", "mobilenetv4_m"]; SEEDS = [42, 43]; K = 3
TRAIN = {"epochs": 1, "bs": 16, "size": 64, "wd": 0.05, "label_smoothing": 0.1, "pretrained": False}
CACHE_PX = 72; HASH_THR = 6; SIM_THR = 0.93; DOSE_RATES = [0.5, 1.0]; TYPE_RATE = 0.5; BUDGET_H = 1.0
OUT = str(BASE / "results08"); RUNS = f"{OUT}/runs"; TAB = f"{OUT}/tables"; FRO = f"{OUT}/frozen"; WORKDIR = str(BASE / "work")
for d in [RUNS, TAB, FRO, WORKDIR, str(BASE / "img")]: os.makedirs(d, exist_ok=True)
RESUMED = os.path.exists(f"{FRO}/images.csv"); NGPU = 2; T0 = time.time(); TOKEN = ""; HF_OUT = HF_DIR = "none"
def save_to_hf(msg): print("[dry run] would save to HF:", msg)
def elapsed(): return f"{(time.time() - T0) / 60:.1f} min"
def display(fig): pass

rng = np.random.default_rng(0); rows = []
def photo(name, arr): p = BASE / "img" / f"{name}.png"; Image.fromarray(arr).save(p); return str(p)
def fresh(y): a = rng.integers(0, 255, (96, 120, 3), dtype=np.uint8); a[:, :, y] //= 3; return a     # class shows as a colour cast
for src, n, classes in [("internal", 120, [0, 1, 2]), ("pubA", 320, [0, 2])]:
    last = {}
    for i in range(n):
        y = classes[i % len(classes)]
        if y in last and rng.random() < 0.3: arr = last[y][:, ::-1] if rng.random() < 0.5 else last[y]      # a copy (same or mirrored)
        else: arr = fresh(y)
        last[y] = arr; rows.append({"id": f"{src}{i:04d}", "path": photo(f"{src}{i:04d}", arr), "disease": CLASSES[y], "source": src})
REAL = pd.DataFrame(rows); it0 = (REAL.source == "internal").values
REAL["split_leak"] = np.where(it0, rng.choice(["train", "val", "test"], len(REAL), p=[0.7, 0.15, 0.15]), "")
REAL["split_clean"] = REAL.split_leak; REAL["view"] = np.where(it0, np.array(["mouth/head", "body/skin", "foot/leg"])[REAL.disease.map(CLASSES.index) % 3], "")
REAL["old_group"] = np.where(it0, np.arange(len(REAL)), -1); REAL["vet_status"] = np.where(it0 & (REAL.split_clean == "test"), "confirmed", "none")
REAL["vet_label"] = np.where(REAL.vet_status == "confirmed", REAL.disease, "")
REAL["y"] = REAL.disease.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
REAL["vet_y"] = REAL.vet_label.map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int)

import smartvet.model.feats as feats
class _Enc:
    def __init__(self, *a, **k): pass
    def cpu(self): return self
def _emb(enc, paths, size=252):                                   # 4x4 thumbnail as the "embedding"; view 0 = upright
    e = torch.stack([torch.tensor(np.asarray(Image.open(p).convert("L").resize((4, 4)), np.float32).ravel()) for p in paths])
    e = torch.nn.functional.normalize(e - e.mean(1, keepdim=True), dim=1); return torch.stack([e, e.flip(1)], 1).half()
feats.TokenEncoder, feats.rotation_embeddings = _Enc, _emb

# ---- the real cells 4-11 ------------------------------------------------------------------------------------------
src = (Path(ROOT) / "notebooks" / "v2" / "08_cv_leakage_paper.py").read_text(encoding="utf-8")
cells = [(b.split("\n", 1)[0].strip(), b.split("\n", 1)[1]) for b in re.split(r"(?m)^# %%", src)[1:] if not b.startswith(" [markdown]")]
ns = dict(globals())
for title, code in cells:
    if int(title.split(".")[0]) < 4: continue
    print(f"\n{'=' * 30} cell {title} {'=' * 30}", flush=True)
    exec(compile(code, f"cell {title}", "exec"), ns)

need = ["frozen/images.csv", "frozen/pairs.csv", "frozen/jobs.json", "tables/main_ladder.csv", "tables/inflation.csv", "tables/leaked_subsets.csv",
        "tables/dose_response.csv", "tables/shortcut_baselines.csv", "tables/image_controls.csv", "tables/efficiency.csv", "tables/leak_rates.csv",
        "tables/public_sets_inflation.csv", "figures/ladder.png", "figures/planted_copies.png", "figures/gain_by_copy_type.png",
        "figures/confusion_matrices.png", "gpu_utilisation.csv", "summary.json", "README.md"]
missing = [f for f in need if not os.path.exists(f"{OUT}/{f}")]
print("\nDRY RUN:", "all expected files written" if missing in ([], ["gpu_utilisation.csv"]) else f"MISSING {missing}", "| folder:", OUT)
sys.exit(0 if missing in ([], ["gpu_utilisation.csv"]) else 1)
