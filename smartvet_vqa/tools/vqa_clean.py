"""Clean photo list for the VQA dataset: one photo per copy group, and a new split.

Reads the copy groups of notebook 08 (_local/outputs/nb08_frozen/images.csv, column dup_group, main rule similarity >= 0.93)
and the photos of the HF dataset zahir9897/cattle-lsd-fmd-vqa. Deletes nothing and does not write to HF.

Rules:
  1. Only internal, real photos (2317).
  2. A copy group with two different class labels is left out and listed for the vet.
  3. In each other group keep one photo: first a photo the vet already answered (--prefer), then largest pixel area,
     then largest JPEG size, then lowest id.
     (This does not detect pasted patches from augmentation; it is a simple rule.)
  4. New split per class, 80/10/10, fixed seed. One photo per group, so no copy can sit in two splits.

Output (results/vqa_clean_v1/): keep.csv, dropped.csv, vet_check.csv, summary.json
Usage: python tools/vqa_clean.py [--prefer <csv with column id>]
"""
import argparse
import io
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = os.path.join(ROOT, "_local", "outputs", "nb08_frozen", "images.csv")
OUT = os.path.join(ROOT, "results", "vqa_clean_v1")
REPO = "zahir9897/cattle-lsd-fmd-vqa"
PARTS = ["train", "validation", "test"]


def photo_sizes():
    """id -> (pixel area, JPEG bytes, old split) from the HF parquet files."""
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download
    from PIL import Image
    load_dotenv(os.path.join(ROOT, ".env"))
    rows = []
    for part in PARTS:
        p = hf_hub_download(REPO, f"data/{part}-00000-of-00001.parquet", repo_type="dataset", token=os.environ.get("HF_TOKEN"))
        df = pd.read_parquet(p, columns=["id", "image"])
        for pid, im in zip(df["id"], df["image"]):
            w, h = Image.open(io.BytesIO(im["bytes"])).size
            rows.append((pid, w * h, len(im["bytes"]), part))
    return pd.DataFrame(rows, columns=["id", "area", "bytes", "old_split"])


def pick(T, prefer=()):
    """T: internal real photos with dup_group, disease, area, bytes. Returns keep, dropped, vet_check tables."""
    nlab = T.groupby("dup_group")["disease"].transform("nunique")
    vet = T[nlab > 1].copy()
    T = T[nlab == 1].copy()
    T["group_size"] = T.groupby("dup_group")["id"].transform("size")
    T["answered"] = T["id"].isin(set(prefer))
    T = T.sort_values(["dup_group", "answered", "area", "bytes", "id"], ascending=[True, False, False, False, True])
    first = ~T.duplicated("dup_group")
    keep, drop = T[first].copy(), T[~first].copy()
    drop["kept_id"] = drop["dup_group"].map(keep.set_index("dup_group")["id"])
    return keep, drop, vet


def split(keep, seed, frac=(0.8, 0.1, 0.1)):
    rng = np.random.default_rng(seed)
    out = pd.Series("", index=keep.index)
    for _, g in keep.sort_values("id").groupby("disease"):
        idx = rng.permutation(g.index.to_numpy())
        a, b = round(frac[0] * len(idx)), round((frac[0] + frac[1]) * len(idx))
        out[idx[:a]], out[idx[a:b]], out[idx[b:]] = "train", "validation", "test"
    return out


def main(seed, prefer_csv=None):
    F = pd.read_csv(FROZEN)
    F = F[(F["source"] == "internal") & (F["kind"] == "real")]
    T = F[["id", "disease", "dup_group", "view", "vet_status", "vet_label"]].merge(photo_sizes(), on="id", how="left")
    missing = int(T["area"].isna().sum())
    T[["area", "bytes"]] = T[["area", "bytes"]].fillna(0)
    prefer = pd.read_csv(prefer_csv)["id"].tolist() if prefer_csv else []
    keep, drop, vet = pick(T, prefer)
    keep["split"] = split(keep, seed)
    os.makedirs(OUT, exist_ok=True)
    cols = ["id", "disease", "split", "dup_group", "group_size", "answered", "view", "old_split", "vet_status", "vet_label"]
    keep.sort_values("id")[cols].to_csv(os.path.join(OUT, "keep.csv"), index=False)
    drop.sort_values("id")[["id", "disease", "dup_group", "kept_id", "old_split"]].to_csv(os.path.join(OUT, "dropped.csv"), index=False)
    vet.sort_values(["dup_group", "id"])[["id", "disease", "dup_group"]].to_csv(os.path.join(OUT, "vet_check.csv"), index=False)
    s = {"photos_in": len(T), "photos_not_found_on_hf": missing, "kept": len(keep), "dropped_as_copies": len(drop),
         "left_out_two_labels": len(vet), "seed": seed, "preferred_ids_given": len(prefer),
         "kept_already_answered": int(keep["answered"].sum()), "dropped_already_answered": int(drop["answered"].sum()), "copy_rule": "notebook 08 dup_group, similarity >= 0.93",
         "kept_per_class": keep["disease"].value_counts().sort_index().to_dict(),
         "in_per_class": T["disease"].value_counts().sort_index().to_dict(),
         "kept_per_split_and_class": {k: v.to_dict() for k, v in pd.crosstab(keep["split"], keep["disease"]).iterrows()},
         "kept_per_view": keep["view"].value_counts().to_dict(),
         "note": "Copies only. Toys, collages, non-cattle and watermarked photos are not removed by this script."}
    json.dump(s, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefer", help="CSV with a column id: photos to keep first (already answered by the vet)")
    a = ap.parse_args()
    main(a.seed, a.prefer)
