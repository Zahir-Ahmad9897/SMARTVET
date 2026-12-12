"""Split v2 of the photo list v1 (gate 1.5 / 1.6), after the laptop vet check of 2026-12-12.

- Labels: a photo the vet kept takes the vet diagnosis (`label_by` = vet; 21 differed from the folder); every other photo keeps
  its folder name (`label_by` = folder, UNVERIFIED). The folder name stays in `label_folder`.
- test = the photos the vet kept (gold labels). A photo of the same `split_group` that the vet did not see is dropped
  (a group cannot cross parts, and an unchecked photo must not enter the gold test).
- train / val = the rest, 90 / 10 by `split_group`, stratified by class and source (StratifiedGroupKFold, 10 folds, seed 42,
  fold 0 = val); groups over BIG photos go to train.
- Blur: the text blurs stay; the decoy blurs are drawn again (same rule as text_clean.py: in each part every class gets the
  largest class share of blurred photos; seed 42). Notebook 11 must be run again: clean_photos_v1.zip has the old decoys.
-> results/cross_check_v1/final_list.csv (columns split, split_v1, label, label_folder, label_by), mask_plan.csv, split_v2.json

  python tools/split_v2.py
"""
import json, os, sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from borderline_review import RES

SEED, FOLDS, BIG = 42, 10, 30
WHY_MATE = "group mate of a vet-checked test photo, not seen by the vet (split v2)"


def main():
    path = os.path.join(RES, "final_list.csv")
    F = pd.read_csv(path, keep_default_na=False)
    V = pd.read_csv(os.path.join(RES, "vet_laptop_answers.csv"), keep_default_na=False)
    gold = V[V.reject.eq("") & V.diagnosis.isin(["FMD", "LSD", "Healthy"])].set_index("id").diagnosis
    if "label_folder" not in F:
        F["label_folder"] = F.label; F["split_v1"] = F.split
    F["label_by"] = np.where(F.id.isin(gold.index), "vet", "folder")
    F["label"] = F.id.map(gold).fillna(F.label_folder)
    keep = F["drop"].eq("")
    assert set(gold.index) <= set(F.id[keep]), "a vet-kept photo is dropped"
    tg = set(F.split_group[F.id.isin(gold.index)])
    mate = keep & F.split_group.isin(tg) & ~F.id.isin(gold.index)
    F.loc[mate, "drop"] = WHY_MATE
    L = F[F["drop"].eq("")].copy()
    L["split"] = "train"; L.loc[L.id.isin(gold.index), "split"] = "test"
    R = L[L.split.eq("train") & (L.groupby("split_group").id.transform("size") <= BIG)]
    folds = list(StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(R, R.label + "|" + R.source, R.split_group))
    L.loc[R.index[folds[0][1]], "split"] = "val"
    assert L.groupby("split_group").split.nunique().max() == 1, "a group crosses two parts"
    F["split"] = ""; F.loc[L.index, "split"] = L.split
    F.to_csv(path, index=False)

    M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False)
    T = M[M.kind.eq("text") & M.id.isin(L.id)].copy()
    Li = L.set_index("id"); T["split"] = T.id.map(Li.split); T["label"] = T.id.map(Li.label)
    real = dict(zip(T.id, T.boxes)); tmpl = sorted(real); rows = []
    rng = np.random.default_rng(SEED); Li["masked"] = Li.index.isin(T.id)
    for s in ["train", "val", "test"]:
        P = Li[Li.split.eq(s)]; share = P.groupby("label").masked.mean().max()
        for c in sorted(P.label.unique()):
            Q = P[P.label.eq(c)]; need = int(round(share * len(Q))) - int(Q.masked.sum())
            if need <= 0:
                continue
            for i in rng.choice(sorted(Q.index[~Q.masked]), size=need, replace=False):
                t = tmpl[rng.integers(len(tmpl))]
                rows.append((i, s, c, "decoy", t, real[t]))
    M2 = pd.concat([T, pd.DataFrame(rows, columns=T.columns)], ignore_index=True)
    assert not M2.id.duplicated().any()
    M2.to_csv(os.path.join(RES, "mask_plan.csv"), index=False)

    Li["blur"] = Li.index.isin(M2.id)
    mixed = L.groupby("split_group").filter(lambda g: g.label.nunique() > 1)
    S = {"version": "v2", "date": "2026-12-12", "photos": len(L), "seed": SEED,
         "rule": f"test = photos kept by the vet (laptop vet check 2026-12-12, vet diagnosis as label); rest: StratifiedGroupKFold {FOLDS} folds on label|source, groups = split_group, fold 0 = val; groups over {BIG} photos forced to train",
         "relabelled_by_vet": F[F.label_by.eq("vet") & F.label.ne(F.label_folder)][["id", "label_folder", "label"]].values.tolist(),
         "dropped_group_mates": F.id[mate].tolist(),
         "per_split_and_class": pd.crosstab(L.split, L.label).to_dict("index"),
         "per_split_and_source": pd.crosstab(L.split, L.source).to_dict("index"),
         "blurred_share": Li.groupby(["split", "label"]).blur.mean().round(4).unstack().to_dict("index"),
         "blur_rows": M2.kind.value_counts().to_dict(),
         "mixed_label_groups": {"groups": int(mixed.split_group.nunique()), "photos": len(mixed), "per_split": mixed.split.value_counts().to_dict()},
         "note": "test labels = vet diagnosis (gold, blind); train and val labels = folder names (UNVERIFIED). Notebook 11 must run again with this mask plan."}
    json.dump(S, open(os.path.join(RES, "split_v2.json"), "w"), indent=1)
    print(pd.crosstab(L.split, L.label, margins=True).to_string())
    print(pd.DataFrame(S["blurred_share"]).T.to_string())
    print("relabelled:", len(S["relabelled_by_vet"]), "| mates dropped:", S["dropped_group_mates"], "| mixed groups:", S["mixed_label_groups"], "| blur rows:", S["blur_rows"])


if __name__ == "__main__":
    main()
