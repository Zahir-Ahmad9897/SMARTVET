"""Split v3 of the photo list v1 (gates 0.1, 1.5, 1.6): internal train / val / test = 80 / 10 / 10 + one external test.

- external = every photo of the held-out sources EXTERNAL (zenodo_fmd: FMD + Healthy, rf_lsdv: LSD), so the model is also
  tested on sources it never saw (gate 0.1). A held-out photo whose copy group (split_group) also holds a photo of another
  source is dropped: an external photo must have no near-copy in the training sources.
- internal = all other sources. Per class: test and val get 10 % each of the class, by whole copy groups, and inside a class
  each source gets its share (stratified by class and source). The photos the vet kept (gold labels, label_by = vet) go to
  test first; the rest of test, all of val and train are filled by random groups (seed 42). Groups over BIG photos go to train.
- Labels: vet diagnosis where the vet kept the photo, else the folder name (UNVERIFIED). The vet must still label the
  test and external photos with label_by = folder (vet_laptop.py page --split3): photos the vet rejects are dropped and this
  script is run again (gold photos stay in test, the gaps are filled again).
- Blur: text blurs stay; decoys drawn again so in each part every class has the same blurred share (as text_clean.py).
-> results/cross_check_v1/final_list.csv (split; old splits in split_v1, split_v2), mask_plan.csv, split_v3.json

- Frozen split (2026-12-13): `freeze` writes the split of every kept photo to split_frozen.csv. While this file exists the
  script draws nothing: each photo keeps its frozen split, also when its label or label_by changes (vet check of val or
  train). A rejected photo just leaves; a photo not in the file stops the script. A new draw needs `--redraw` and is a new
  dataset version: write the frozen file again after it.

  python tools/split_v3.py            (uses split_frozen.csv when it exists)
  python tools/split_v3.py freeze     (writes split_frozen.csv from final_list.csv, changes nothing else)
  python tools/split_v3.py check      (final_list.csv against split_frozen.csv, changes nothing)
"""
import json, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from borderline_review import RES

SEED, SHARE, BIG = 42, 0.10, 30
EXTERNAL = ["zenodo_fmd", "rf_lsdv"]
WHY_EXT = "held-out source photo with a near-copy in another source (split v3 external test)"


def take(pool, n, rng):
    """Random whole groups from one class, each source getting its share of n."""
    G = pool.groupby("split_group").agg(source=("source", "first"), n=("id", "size")).reset_index()
    G = G.iloc[rng.permutation(len(G))]
    quota = (pool.source.value_counts(normalize=True) * n).round().astype(int)
    out = []
    for s, q in quota.items():
        got = 0
        for g, k in G[G.source.eq(s)][["split_group", "n"]].itertuples(index=False):
            if got >= q:
                break
            out.append(g); got += k
    return out


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASKS = os.path.join(ROOT, "_local", "cache", "nb14", "nb14_background_check_v1", "masks_64.npz")
FREEZE_TEST = True  # 2026-12-12: test = the copy groups of the vet-kept photos only (rounds 1 and 2), no filling
MAX_HIDE = 0.10  # a decoy box may cover at most this share of the animal (64x64 mask of notebook 14)


def hidden(mask, boxes):
    """Share of the animal pixels of one photo that the boxes cover."""
    cover = np.zeros((64, 64), bool)
    for x0, y0, x1, y1 in json.loads(boxes):
        cover[int(round(y0 * 64)):int(round(y1 * 64)), int(round(x0 * 64)):int(round(x1 * 64))] = True
    return float((mask & cover).sum()) / max(1, int(mask.sum()))


def plan_blur(L, M):
    """Text blurs stay. Decoys: every class gets the largest class share of blurred photos in each part.
    A decoy copies the box of a text photo, but only a box that covers <= MAX_HIDE of the animal is used
    (2026-12-12: a decoy hid the mouth of x03569). Photos with no animal found are used last."""
    assert os.path.exists(MASKS), "get masks_64.npz of notebook 14 from HF smartvet-sg-results into " + MASKS
    z = np.load(MASKS, allow_pickle=True); mask = dict(zip(map(str, z["ids"]), z["masks"]))
    T = M[M.kind.eq("text") & M.id.isin(L.id)].copy()
    Li = L.set_index("id"); T["split"] = T.id.map(Li.split); T["label"] = T.id.map(Li.label)
    real = dict(zip(T.id, T.boxes)); tmpl = sorted(real); rows = []; stat = {"over_limit": 0, "no_animal": 0}
    rng = np.random.default_rng(SEED); Li["masked"] = Li.index.isin(T.id)
    for s in ["train", "val", "test", "external"]:
        P = Li[Li.split.eq(s)]; share = P.groupby("label").masked.mean().max()
        for c in sorted(P.label.unique()):
            Q = P[P.label.eq(c)]; need = int(round(share * len(Q))) - int(Q.masked.sum())
            if need <= 0: continue
            cand = list(rng.permutation(sorted(Q.index[~Q.masked]))); got, spare = [], []
            for i in cand:
                if len(got) == need: break
                m = mask[i]
                if not m.any(): spare.append((1.0, i, None)); continue
                h = [(hidden(m, real[t]), t) for t in (tmpl[k] for k in rng.permutation(len(tmpl)))]
                ok = [t for v, t in h if v <= MAX_HIDE]
                if ok: got.append((i, ok[0]))
                else: spare.append((min(h)[0], i, min(h)[1]))
            for v, i, t in sorted(spare, key=lambda x: (x[0], x[1]))[:need - len(got)]:  # only if too few photos fit
                if t is None: t = min(tmpl, key=lambda k: sum((b[2] - b[0]) * (b[3] - b[1]) for b in json.loads(real[k]))); stat["no_animal"] += 1
                else: stat["over_limit"] += 1
                got.append((i, t))
            rows += [(i, s, c, "decoy", t, real[t]) for i, t in got]
    M2 = pd.concat([T, pd.DataFrame(rows, columns=T.columns)], ignore_index=True)
    assert not M2.id.duplicated().any()
    M2.attrs["decoy_rule"] = dict(max_hide=MAX_HIDE, **stat)
    return M2


FROZEN = os.path.join(RES, "split_frozen.csv")


def freeze():
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False)
    L = F[F["drop"].eq("")]
    assert L.split.isin(["train", "val", "test", "external"]).all(), "a kept photo has no split"
    assert L.groupby("split_group").split.nunique().max() == 1, "a group crosses two parts"
    assert not os.path.exists(FROZEN) or "--force" in sys.argv, "split_frozen.csv exists (use --force for a new dataset version)"
    Z = L[["id", "split_group", "split"]].assign(version="v3", frozen=pd.Timestamp.now().strftime("%Y-%m-%d"))
    Z.to_csv(FROZEN, index=False)
    print("frozen:", len(Z), "photos", Z.split.value_counts().to_dict())


def frozen_split(L):
    """Split of each kept photo from split_frozen.csv; stops when a photo is new or its copy group changed."""
    Z = pd.read_csv(FROZEN, keep_default_na=False).set_index("id")
    new = L.id[~L.id.isin(Z.index)]
    assert new.empty, f"{len(new)} kept photos are not in split_frozen.csv, e.g. {new.tolist()[:5]}: give them a split by hand or make a new version"
    moved = L.id[L.split_group.values != Z.split_group.reindex(L.id).values]
    assert moved.empty, f"{len(moved)} photos changed copy group since the freeze, e.g. {moved.tolist()[:5]}"
    return Z.split.reindex(L.id).values


def check():
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False)
    L = F[F["drop"].eq("")]
    bad = int((frozen_split(L) != L.split.values).sum())
    Z = pd.read_csv(FROZEN)
    print("kept photos:", len(L), "| frozen:", len(Z), "| left the list since the freeze:", int((~Z.id.isin(L.id)).sum()), "| split differs:", bad)
    assert bad == 0, "final_list.csv does not follow split_frozen.csv"


def main():
    path = os.path.join(RES, "final_list.csv")
    F = pd.read_csv(path, keep_default_na=False)
    if "split_v2" not in F:
        F["split_v2"] = F.split
    keep = F["drop"].eq("")
    srcs = F[keep].groupby("split_group").source.agg(lambda s: frozenset(s))
    cross = set(srcs[srcs.map(lambda s: bool(s & set(EXTERNAL)) and len(s) > 1)].index)
    m = keep & F.source.isin(EXTERNAL) & F.split_group.isin(cross)
    F.loc[m, "drop"] = WHY_EXT
    L = F[F["drop"].eq("")].copy()
    assert L.groupby("split_group").label.nunique().max() == 1, "a group holds two labels"
    use_frozen = os.path.exists(FROZEN) and "--redraw" not in sys.argv
    L["split"] = np.where(L.source.isin(EXTERNAL), "external", "train")
    I = L[L.split.eq("train")]
    size = I.groupby("split_group").id.transform("size")
    gold_g = set(I.split_group[I.label_by.eq("vet")])
    rng = np.random.default_rng(SEED)
    test_g, val_g = set(gold_g), set()
    for c in sorted(I.label.unique()):
        C = I[I.label.eq(c)]; target = int(round(SHARE * len(C)))
        free = C[~C.split_group.isin(gold_g) & (size[C.index] <= BIG)]
        if not FREEZE_TEST:  # until 2026-12-12 the test was filled up to 10 % with photos the vet had not seen
            test_g |= set(take(free, max(0, target - int(C.split_group.isin(gold_g).sum())), rng))
        free = free[~free.split_group.isin(test_g)]
        val_g |= set(take(free, target, rng))
    L.loc[L.split.eq("train") & L.split_group.isin(test_g), "split"] = "test"
    L.loc[L.split.eq("train") & L.split_group.isin(val_g), "split"] = "val"
    if use_frozen:
        L["split"] = frozen_split(L)
    assert L.groupby("split_group").split.nunique().max() == 1, "a group crosses two parts"
    F["split"] = ""; F.loc[L.index, "split"] = L.split
    F.to_csv(path, index=False)
    M2 = plan_blur(L, pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False))
    M2.to_csv(os.path.join(RES, "mask_plan.csv"), index=False)
    L["blur"] = L.id.isin(M2.id)
    S = {"version": "v3", "date": "2026-12-12", "photos": len(L), "seed": SEED, "external_sources": EXTERNAL,
         "rule": "external = held-out sources (photos with a near-copy in another source dropped); internal: test = copy groups of the vet-kept photos only (frozen 2026-12-12, no filling), 10 % val per class by whole copy groups, each source its share; rest train; groups over 30 photos to train",
         "dropped_external_copies": F.id[F["drop"].eq(WHY_EXT)].tolist(),
         "per_split_and_class": pd.crosstab(L.split, L.label).to_dict("index"),
         "share_per_split": L.split.value_counts(normalize=True).round(3).to_dict(),
         "per_split_and_source": pd.crosstab(L.split, L.source).to_dict("index"),
         "label_by_per_split": pd.crosstab(L.split, L.label_by).to_dict("index"),
         "blurred_share": L.groupby(["split", "label"]).blur.mean().round(4).unstack().to_dict("index"),
         "blur_rows": M2.kind.value_counts().to_dict(),
         "decoy_rule": M2.attrs["decoy_rule"],
         "frozen_split_used": bool(use_frozen),
         "note": "test photos with label_by = folder are copies in the group of a vet-kept photo. Notebook 11 must run again with this mask plan."}
    json.dump(S, open(os.path.join(RES, "split_v3.json"), "w"), indent=1)
    print(pd.crosstab(L.split, L.label, margins=True).to_string())
    print(pd.crosstab(L.split, L.label_by).to_string())
    print(pd.DataFrame(S["blurred_share"]).T.to_string())
    print("external copies dropped:", len(S["dropped_external_copies"]), "| shares:", S["share_per_split"])


if __name__ == "__main__":
    {"freeze": freeze, "check": check}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
