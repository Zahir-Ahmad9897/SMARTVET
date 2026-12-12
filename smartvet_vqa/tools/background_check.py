"""Gate 1.7 (background shortcut, animal masked out): result of Kaggle notebook 14.

    python tools/background_check.py pull      # small tables + mask sheet of HF nb14_background_check_v2/ -> results/background_check_v2/
    python tools/background_check.py dryrun    # runs cells 5-6 of notebook 14 on random features (checks the code, not the numbers)

No model runs on this computer.
"""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HF_OUT, HF_DIR = "zahir9897/smartvet-sg-results", "nb14_background_check_v2"     # run 2 on the final list (split v3); run 1 = nb14_background_check_v1, results/background_check_v1
RES = ROOT / "results" / "background_check_v2"
FILES = ["masks.csv", "probe_results.csv", "per_source.csv", "summary.json", "mask_sheet.jpg"]
NB = ROOT / "notebooks" / "v2" / "14_background_check.py"


def pull():
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download
    load_dotenv(ROOT / ".env")
    RES.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        p = hf_hub_download(HF_OUT, f"{HF_DIR}/{f}", repo_type="model", force_download=True)
        (RES / f).write_bytes(Path(p).read_bytes())
        print("saved", RES / f)
    s = json.loads((RES / "summary.json").read_text())
    print(json.dumps({k: s[k] for k in ("animal_found_per_class", "mask_share_mean_per_class", "class_test")}, indent=1))


def dryrun():
    """Cells 5 and 6 with the real list v1 and random features: the code must run end to end."""
    cells = re.split(r"^# %% ", NB.read_text(encoding="utf-8"), flags=re.M)
    code = {c.split("\n", 1)[0].split(".")[0].strip(): c.split("\n", 1)[1] for c in cells if c[:1].isdigit()}
    L = pd.read_csv(ROOT / "results/cross_check_v1/final_list.csv", keep_default_na=False)
    M = L[L["drop"] == ""].copy().reset_index(drop=True)
    rng = np.random.default_rng(0)
    C = pd.read_csv(ROOT / "results/cross_check_v1/collage_decision.csv"); M["collage"] = M.id.isin(set(C.id[C.answer == "collage"])).astype(int)
    M["animal_found"] = (rng.random(len(M)) > 0.15).astype(int)
    M["mask_share"] = np.where(M.animal_found == 1, rng.uniform(0.02, 0.99, len(M)), 0.0)
    cls = {c: rng.normal(size=8) for c in M.label.unique()}
    sig = np.stack([cls[c] for c in M.label]) * 0.3                 # weak class signal, so the scores are above chance
    FEAT = {f"dino_{v}": np.c_[rng.normal(size=(len(M), 32)), sig] for v in ("full", "background", "animal", "mask")}
    out = ROOT / "_local" / "outputs" / "nb14_dryrun"; out.mkdir(parents=True, exist_ok=True)
    g = {"M": M, "FEAT": FEAT, "np": np, "pd": pd, "json": json, "time": __import__("time"), "T0": 0, "SEED": 42, "N_BOOT": 50,
         "OUT": str(out), "ENC": "fake", "SIZE": 252, "ANIMALS": "cow,sheep,horse", "MIN_SCORE": 0.5, "GROW": 0.03,
         "MIN_SHARE": 0.05, "MAX_SHARE": 0.90, "NGPU": 0, "n_work": 0, "save": lambda msg: print("save skipped:", msg)}
    exec(code["5"], g); exec(code["6"], g)
    print("dry run ok: tables in", out)


if __name__ == "__main__":
    {"pull": pull, "dryrun": dryrun}[sys.argv[1]]()
