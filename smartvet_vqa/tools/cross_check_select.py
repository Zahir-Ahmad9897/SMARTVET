"""Stage 2 of the copy cross-check: read the result of Kaggle notebook 09 and list the new photos to keep.

Notebook 09 runs the notebook 08 copy rule (file hash, image hash, rotation-aware DINOv2 similarity >= 0.93) on the
2,317 project photos plus the photos kept by tools/cross_check.py. This script keeps a new photo when its copy group
holds no project photo, and keeps one photo per group (first source in --order, then lowest id).

  python tools/cross_check_select.py [--order cows_fmd lumpy_unbal zenodo_fmd mendeley_lumpy]
Output: results/cross_check_v1/final_keep.csv, final_summary.json
"""
import argparse
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "cross_check_v1")
HF_OUT, HF_DIR = "zahir9897/smartvet-sg-results", "nb09_cross_check_v1"
# folder name -> project class. zenodo_fmd: "1" = FMD, "0" = Healthy (the student read this on the source page, 2026-12-11;
# the page was not re-read by the tool author). All labels stay UNVERIFIED until the vet checks them. A folder not listed here gets an empty label.
LABEL = {"foot-and-mouth": "FMD", "fmd": "FMD", "lumpy": "LSD", "lumpy1": "LSD", "lsd": "LSD", "lumpy skin": "LSD",
         "healthy": "Healthy", "healthy fmd": "Healthy", "healthy lsd": "Healthy", "normal skin": "Healthy"}
LABEL_BY_SOURCE = {("zenodo_fmd", "1"): "FMD", ("zenodo_fmd", "0"): "Healthy"}


def label(source, cls):
    return LABEL_BY_SOURCE.get((source, str(cls)), LABEL.get(str(cls).strip().lower(), ""))


def select(T, order=()):
    """T: images.csv of notebook 09 (id, source, class, rel, dup_group). Returns (kept new photos, table with status)."""
    T = T.copy()
    internal = T["source"] == "internal"
    linked = T["dup_group"].isin(set(T.loc[internal, "dup_group"]))
    T["status"] = "internal"
    T.loc[~internal & linked, "status"] = "copy_of_project"
    T.loc[~internal & ~linked, "status"] = "new"
    new = T[T["status"] == "new"].copy()
    rank = {s: k for k, s in enumerate(order)}
    new["_r"] = new["source"].map(rank).fillna(len(rank))
    keep = new.sort_values(["dup_group", "_r", "id"]).drop_duplicates("dup_group").drop(columns="_r")
    T.loc[T["status"].eq("new") & ~T["id"].isin(keep["id"]), "status"] = "copy_of_new"
    return keep, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", nargs="*", default=[])
    a = ap.parse_args()
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download
    load_dotenv(os.path.join(ROOT, ".env"))
    get = lambda f: hf_hub_download(HF_OUT, f"{HF_DIR}/{f}", repo_type="model", token=os.environ.get("HF_TOKEN"), force_download=True)
    T = pd.read_csv(get("images.csv"), keep_default_na=False)
    N = pd.read_csv(get("nearest.csv"), keep_default_na=False)
    keep, T = select(T, a.order)
    keep = keep.merge(N[["id", "best_internal", "sim_internal"]], on="id", how="left")
    keep["label"] = [label(a_, b_) for a_, b_ in zip(keep["source"], keep["class"])]
    os.makedirs(OUT, exist_ok=True)
    keep[["id", "source", "class", "label", "rel", "dup_group", "best_internal", "sim_internal"]].to_csv(os.path.join(OUT, "final_keep.csv"), index=False)
    new = T[T["source"] != "internal"]
    s = {"rule": "notebook 09: md5, image hash <= 6, rotation-aware DINOv2-B similarity >= 0.93",
         "new_photos_checked": len(new), "status": new["status"].value_counts().to_dict(), "kept": len(keep),
         "kept_per_source_class": {f"{k[0]}/{k[1]}": int(v) for k, v in keep.groupby(["source", "class"]).size().items()},
         "kept_per_label": keep["label"].replace("", "no label").value_counts().to_dict(),
         "note": "Class names come from folder names (UNVERIFIED). Bad photos (toys, collages, non-cattle) are not removed here."}
    json.dump(s, open(os.path.join(OUT, "final_summary.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
