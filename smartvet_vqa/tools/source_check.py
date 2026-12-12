"""Gates 1.4 (source shortcut) and 1.7 (border shortcut): result of Kaggle notebook 13.

    python tools/source_check.py upload    # ids of the photos marked as collage -> HF nb13_source_check_v2/input/collage_ids.csv (read by notebooks 13 and 14)
    python tools/source_check.py pull      # small tables of HF nb13_source_check_v2/ -> results/source_check_v2/
    python tools/source_check.py dryrun    # runs cells 5-6 of notebook 13 on random features (checks the code, not the numbers)

No model runs on this computer.
"""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HF_OUT, HF_DIR = "zahir9897/smartvet-sg-results", "nb13_source_check_v2"     # run 2 on the final list (split v3); run 1 = nb13_source_check_v1, results/source_check_v1
RES = ROOT / "results" / "source_check_v2"
FILES = ["probe_results.csv", "per_source.csv", "loso.csv", "summary.json"]
NB = ROOT / "notebooks" / "v2" / "13_source_check.py"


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
    print(json.dumps({k: s[k] for k in s if k[:2] in ("A_", "B_", "C_", "D_", "E_") or k.startswith("cramers")}, indent=1))


def upload():
    import os
    from dotenv import load_dotenv
    from huggingface_hub import HfApi
    load_dotenv(ROOT / ".env")
    C = pd.read_csv(ROOT / "results/cross_check_v1/collage_decision.csv")
    f = ROOT / "_local" / "outputs" / "collage_ids.csv"; C[C.answer == "collage"][["id"]].to_csv(f, index=False)
    HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj=str(f), path_in_repo=f"{HF_DIR}/input/collage_ids.csv", repo_id=HF_OUT,
                                                    repo_type="model", commit_message="nb13 / nb14 input: ids of the photos marked as collage")
    print("uploaded:", int((C.answer == "collage").sum()), "collage ids")


def dryrun():
    """Cells 5 and 6 with the real list v1 and random features: the code must run end to end."""
    cells = re.split(r"^# %% ", NB.read_text(encoding="utf-8"), flags=re.M)
    code = {c.split("\n", 1)[0].split(".")[0].strip(): c.split("\n", 1)[1] for c in cells if c[:1].isdigit()}
    L = pd.read_csv(ROOT / "results/cross_check_v1/final_list.csv", keep_default_na=False)
    M = L[L["drop"] == ""].copy().reset_index(drop=True)
    M["w_used"], M["h_used"], M["w"], M["h"] = 800, 600, 800, 600
    C = pd.read_csv(ROOT / "results/cross_check_v1/collage_decision.csv"); M["collage"] = M.id.isin(set(C.id[C.answer == "collage"])).astype(int)
    M["src"] = M.source.where(M.source.map(M.source.value_counts()) >= 20, "other")
    rng = np.random.default_rng(0)
    cls = {c: rng.normal(size=8) for c in M.label.unique()}
    sig = np.stack([cls[c] for c in M.label])                       # weak class signal, so the scores are above chance
    FEAT = {f: np.c_[rng.normal(size=(len(M), d)), sig] for f, d in
            [("dino_full", 32), ("dino_border", 32), ("thumb8", 16), ("colour_hist", 16), ("size", 4)]}
    out = ROOT / "_local" / "outputs" / "nb13_dryrun"; out.mkdir(parents=True, exist_ok=True)
    g = {"M": M, "FEAT": FEAT, "np": np, "pd": pd, "json": json, "time": __import__("time"), "T0": 0, "SEED": 42, "N_BOOT": 50,
         "OUT": str(out), "ENC": "fake", "SIZE": 252, "BORDER": 0.15, "NGPU": 0, "n_work": 0,
         "save": lambda msg: print("save skipped:", msg)}
    exec(code["5"], g); exec(code["6"], g)
    print("dry run ok: tables in", out)


if __name__ == "__main__":
    {"pull": pull, "dryrun": dryrun, "upload": upload}[sys.argv[1]]()
