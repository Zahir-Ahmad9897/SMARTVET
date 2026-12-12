"""Photos per class and source in the final list of notebook 09 (kept project photos + kept new photos).

  python tools/cross_check_counts.py        -> results/cross_check_v1/class_counts.csv

Project photos: one per copy group (images.csv on HF); a group with two class names counts as "mixed".
New photos: results/cross_check_v1/final_keep.csv. The Roboflow set lsdv-detection has no class folder, so the class is
read from the file name (Lumpy_Skin -> LSD, Normal_Skin -> Healthy); "ezgif-frame" files are video frames with no class.
All class names here come from folder or file names: UNVERIFIED until the vet checks them.
"""
import os, re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "cross_check_v1")
NAME = {"Lumpy_Skin": "LSD", "Lumpy_Skin_png": "LSD", "Normal_Skin": "Healthy"}


def name_class(rel):
    stem = re.sub(r"[-_ ]*\d+.*$", "", os.path.basename(rel).split(".rf.")[0])
    return NAME.get(stem, "no class (video frame)" if stem.startswith("ezgif") else "no class")


def counts(T, K):
    """T: images.csv of notebook 09. K: final_keep.csv. Returns a table source x class."""
    I = T[T.source == "internal"]
    g = I.groupby("dup_group")["class"].agg(lambda s: sorted(set(s)))
    P = pd.DataFrame({"source": "project", "label": [c[0] if len(c) == 1 else "mixed" for c in g]})
    N = K[["source", "label", "rel"]].copy()
    m = N.label == ""; N.loc[m, "label"] = N.loc[m, "rel"].map(name_class)
    return pd.concat([P, N[["source", "label"]]]).groupby(["source", "label"]).size().unstack(fill_value=0)


if __name__ == "__main__":
    from borderline_review import hf
    T = pd.read_csv(hf("images.csv"), keep_default_na=False)
    K = pd.read_csv(os.path.join(RES, "final_keep.csv"), keep_default_na=False)
    C = counts(T, K); C.loc["TOTAL"] = C.sum(); C["all"] = C.sum(axis=1)
    C.to_csv(os.path.join(RES, "class_counts.csv")); print(C.to_string())
