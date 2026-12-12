"""Split of the frozen photo list v1 (gate 1.6): train / val / test = 80 / 10 / 10.

- All photos of one `split_group` (copies and near-copies, similarity >= 0.90) go to the same part.
- Stratified by class and source together (StratifiedGroupKFold, 10 folds, seed 42): fold 0 = test, fold 1 = val, rest = train.
- Groups with more than BIG photos go to train (one such group would fill a large piece of a 10% part).
-> column `split` in results/cross_check_v1/final_list.csv (empty for dropped rows) and results/cross_check_v1/split_v1.json

  python tools/split_v1.py
"""
import json, os, sys

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from borderline_review import RES

SEED, FOLDS, BIG = 42, 10, 30


def make_split(L):
    size = L.groupby("split_group").id.transform("size")
    big = size > BIG
    R = L[~big]
    y = R.label + "|" + R.source
    sgk = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(sgk.split(R, y, R.split_group))
    s = pd.Series("train", index=L.index)
    s[R.index[folds[0][1]]] = "test"
    s[R.index[folds[1][1]]] = "val"
    return s, big


if __name__ == "__main__":
    path = os.path.join(RES, "final_list.csv")
    F = pd.read_csv(path, keep_default_na=False)
    keep = F["drop"].eq("")
    L = F[keep].copy()
    L["split"], big = make_split(L)
    assert L.groupby("split_group").split.nunique().max() == 1, "a group crosses two parts"
    F["split"] = ""; F.loc[L.index, "split"] = L.split
    F.to_csv(path, index=False)
    mixed = L.groupby("split_group").filter(lambda g: g.label.nunique() > 1)
    S = {"version": "v1", "date": "2026-12-11", "photos": len(L), "seed": SEED, "rule": f"StratifiedGroupKFold {FOLDS} folds on label|source, groups = split_group (sim >= 0.90); fold 0 test, fold 1 val; groups over {BIG} photos forced to train",
         "per_split": L.split.value_counts().to_dict(),
         "per_split_and_class": pd.crosstab(L.split, L.label).to_dict("index"),
         "class_share_per_split": pd.crosstab(L.split, L.label, normalize="index").round(3).to_dict("index"),
         "per_split_and_source": pd.crosstab(L.split, L.source).to_dict("index"),
         "groups_forced_to_train": {g: int(n) for g, n in L[big].split_group.value_counts().items()},
         "groups_per_split": L.groupby("split").split_group.nunique().to_dict(),
         "mixed_label_groups": {"groups": int(mixed.split_group.nunique()), "photos": len(mixed), "per_split": mixed.split.value_counts().to_dict()},
         "fixed_photos_per_split": L[L.fix.ne("")].split.value_counts().to_dict(),
         "note": "Class names UNVERIFIED (folder names). The test part is not vet-checked yet (gate 1.5). New split: it does not match the old split of cattle-lsd-fmd-vqa."}
    json.dump(S, open(os.path.join(RES, "split_v1.json"), "w"), indent=1)
    print(pd.crosstab(L.split, L.label, margins=True).to_string())
    print(pd.crosstab(L.split, L.label, normalize="index").round(3).to_string())
    print(pd.crosstab(L.source, L.split).to_string())
    print("forced to train:", S["groups_forced_to_train"], "| mixed-label groups:", S["mixed_label_groups"])
