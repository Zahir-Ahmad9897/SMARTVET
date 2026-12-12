"""Copy cross-check of new photo folders against the project photos (stage 1: file and image hashes, CPU only).

Reference = all 2,317 photos of the HF set zahir9897/cattle-lsd-fmd-vqa at tag v1-qwen-2317 (kept and dropped ones:
a new photo that copies a dropped copy is still not new).
A new photo is linked when its MD5 is equal (exact), or pHash AND dHash distances are both <= 6 (near, the rule of
smartvet/data/dedup.py), also tried against the mirrored photo (flip).
This is NOT the full notebook 08 rule: crops, rotations and stronger edits need the embedding search (DINOv2, GPU).
So "new_unique" here is an upper limit.

  python tools/cross_check.py --src cows_fmd="D:/Research/FYP/VQA Datasets/Cows FMD datasets" \
                              --src lumpy_unbal="D:/Research/FYP/VQA Datasets/LumpySkinDisease/lumpy_unbalanced"
Output: results/cross_check_v1/photos.csv (one row per new photo), summary.json
"""
import argparse
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "cross_check_v1")
REPO, TAG = "zahir9897/cattle-lsd-fmd-vqa", "v1-qwen-2317"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)


def sig(data):
    """bytes -> (md5, phash, dhash, phash of mirror, dhash of mirror) or None if unreadable."""
    import imagehash
    try:
        im = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return None
    fl = ImageOps.mirror(im)
    return (hashlib.md5(data).hexdigest(), imagehash.phash(im).hash.flatten(), imagehash.dhash(im).hash.flatten(),
            imagehash.phash(fl).hash.flatten(), imagehash.dhash(fl).hash.flatten())


def pack(rows, k):
    return np.packbits(np.array([r[k] for r in rows], dtype=bool), axis=1)


def nearest(pa, da, pb, db, thr=6):
    """For each row of a: index of the closest linked row of b (both distances <= thr), or -1."""
    out = np.full(len(pa), -1)
    for i in range(len(pa)):
        dp = POP[np.bitwise_xor(pb, pa[i])].sum(1)
        dd = POP[np.bitwise_xor(db, da[i])].sum(1)
        ok = np.where((dp <= thr) & (dd <= thr))[0]
        if len(ok): out[i] = ok[np.argmin(np.maximum(dp[ok], dd[ok]))]
    return out


def reference():
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download
    load_dotenv(os.path.join(ROOT, ".env"))
    ids, data = [], []
    for p in ["train", "validation", "test"]:
        f = hf_hub_download(REPO, f"data/{p}-00000-of-00001.parquet", repo_type="dataset", revision=TAG, token=os.environ.get("HF_TOKEN"))
        df = pd.read_parquet(f, columns=["id", "image"])
        ids += list(df["id"]); data += [im["bytes"] for im in df["image"]]
    return ids, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True, help="name=folder (class = first folder below it)")
    a = ap.parse_args()
    files = []
    for s in a.src:
        name, folder = s.split("=", 1)
        for dp, _, fn in os.walk(folder):
            for f in fn:
                if os.path.splitext(f)[1].lower() in EXT:
                    rel = os.path.relpath(os.path.join(dp, f), folder)
                    files.append((name, rel.split(os.sep)[0] if os.sep in rel else "", os.path.join(dp, f), rel))
    rid, rdata = reference()
    with ThreadPoolExecutor(6) as ex:
        R = list(ex.map(sig, rdata))
        N = list(ex.map(lambda t: sig(open(t[2], "rb").read()), files))
    bad = [i for i, x in enumerate(N) if x is None]
    files = [f for i, f in enumerate(files) if i not in set(bad)]; N = [x for x in N if x is not None]
    assert all(r is not None for r in R)
    rmd5 = {r[0]: i for i, r in enumerate(R)}
    rp, rd = pack(R, 1), pack(R, 2)
    np_, nd, nfp, nfd = pack(N, 1), pack(N, 2), pack(N, 3), pack(N, 4)
    exact = np.array([rmd5.get(x[0], -1) for x in N])
    near, flip = nearest(np_, nd, rp, rd), nearest(nfp, nfd, rp, rd)
    link = np.where(exact >= 0, exact, np.where(near >= 0, near, flip))
    kind = np.where(exact >= 0, "exact", np.where(near >= 0, "near", np.where(flip >= 0, "flip", "")))

    # copies among the new photos themselves (same rule), union-find
    par = list(range(len(N)))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    first = {}
    for i, x in enumerate(N):
        if x[0] in first: par[find(i)] = find(first[x[0]])
        else: first[x[0]] = i
    for i in range(len(N)):
        for pb, db in ((np_, nd), (nfp, nfd)):
            dp = POP[np.bitwise_xor(pb[i + 1:], np_[i])].sum(1); dd = POP[np.bitwise_xor(db[i + 1:], nd[i])].sum(1)
            for j in np.where((dp <= 6) & (dd <= 6))[0]: par[find(i + 1 + int(j))] = find(i)
    grp = np.array([find(i) for i in range(len(N))])

    T = pd.DataFrame(files, columns=["source", "class", "path", "rel"]).drop(columns="path")
    T["copy_of_project_photo"] = [rid[k] if k >= 0 else "" for k in link]
    T["copy_type"] = kind
    T["new_group"] = grp
    linked_groups = set(T.loc[T["copy_type"] != "", "new_group"])
    T["status"] = np.where(T["copy_type"] != "", "copy_of_project", np.where(T["new_group"].isin(linked_groups), "copy_of_a_copy", "new"))
    new = T[T["status"] == "new"]
    T["keep"] = False
    T.loc[new.drop_duplicates("new_group").index, "keep"] = True
    os.makedirs(OUT, exist_ok=True)
    T.to_csv(os.path.join(OUT, "photos.csv"), index=False)
    s = {"rule": "stage 1 only: MD5, pHash+dHash <= 6, also mirrored. Upper limit of new photos; embedding search not run.",
         "reference_photos": len(R), "new_photos_read": len(T), "unreadable": len(bad),
         "per_source": {}}
    for (src, cls), g in T.groupby(["source", "class"]):
        s["per_source"][f"{src}/{cls}"] = {"photos": len(g), "copy_of_project": int((g["status"] == "copy_of_project").sum()),
                                           "by_type": g.loc[g["copy_type"] != "", "copy_type"].value_counts().to_dict(),
                                           "copy_of_a_copy": int((g["status"] == "copy_of_a_copy").sum()),
                                           "new_photos": int((g["status"] == "new").sum()), "new_unique_kept": int(g["keep"].sum())}
    s["new_unique_total"] = int(T["keep"].sum())
    json.dump(s, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
