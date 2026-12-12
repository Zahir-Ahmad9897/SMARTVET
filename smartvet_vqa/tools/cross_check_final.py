"""Final photo list of notebook 09 with the group that must stay in one split.

  python tools/cross_check_final.py        -> results/cross_check_v1/final_list.csv, final_list_check.json

Kept photos: one per copy group (similarity 0.93; a project photo first, then the first row), the same rule as the
final-list check of notebook 09. split_group = group at similarity 0.90 (column dup_group_s090 of images.csv): every
photo of one split_group goes to the same side (train, validation or test), so a copy the rule missed between 0.90
and 0.93 cannot be in train and test at once. No photo is removed for this.
drop = why a photo leaves the list: not a real photo (results/cross_check_v1/not_real.csv, from tools/drawing_check.py and the
hand checks) or a video frame with no class. black_corners / grey_share (photo_flags.csv) are flags. fix / fix_angle / fix_box
(photo_fix.csv, tools/photo_fix.py): turn the photo by fix_angle (PIL rotate, expand=True), then cut fix_box (x0 y0 x1 y1).
Also dropped (student decision 2026-12-11): stretched strips after the fix, the 2 photos the fix cannot save, and cut-outs on
a plain background (drawing_eye.csv). The list is frozen as v1 on 2026-12-11 (final_list_check.json -> frozen).
Class names are UNVERIFIED (folder or file names).
"""
import json, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from borderline_review import RES, hf
from cross_check_counts import name_class
from cross_check_select import label

STRIP = 2.5        # a fixed photo whose long side is over 2.5 x its short side is a stretched strip (dropped)


def final_list(T):
    it = T.source.eq("internal").to_numpy(); g = T.dup_group.to_numpy()
    order = np.lexsort((np.arange(len(T)), ~it)); keep = np.sort(order[np.unique(g[order], return_index=True)[1]])
    F = T.iloc[keep][["id", "source", "class", "rel", "dup_group", "dup_group_s090"]].rename(columns={"dup_group_s090": "split_group"}).copy()
    F["label"] = [c if s == "internal" else label(s, c) for s, c in zip(F.source, F["class"])]
    m = F.label.eq("") | F.label.isna(); F.loc[m, "label"] = F.loc[m, "rel"].map(name_class)
    F["drop"] = ""                                             # why a photo leaves the list ("" = stays)
    f = os.path.join(RES, "not_real.csv")
    if os.path.exists(f):
        N = pd.read_csv(f); F["drop"] = F.id.map(dict(zip(N.id, "not a real photo (" + N.reason + ")"))).fillna("")
    F.loc[F.label.eq("no class (video frame)") & F["drop"].eq(""), "drop"] = "video frame, no class"
    f = os.path.join(RES, "photo_flags.csv")                   # flags only, nothing is dropped for them
    if os.path.exists(f):
        G = pd.read_csv(f).set_index("id"); F["black_corners"] = F.id.map(G.black_corners).fillna(0).astype(int); F["grey_share"] = F.id.map(G.grey).fillna(0)
    f = os.path.join(RES, "photo_fix.csv")                     # how to cut the photo before use (tools/photo_fix.py); "" = use as it is
    if os.path.exists(f):
        X = pd.read_csv(f, keep_default_na=False); X = X[~X.action.str.startswith("none")].set_index("id")
        F["fix"] = F.id.map(X.action).fillna(""); F["fix_angle"] = F.id.map(X.angle).fillna(0.0)
        F["fix_box"] = F.id.map(X.x0.astype(str) + " " + X.y0.astype(str) + " " + X.x1.astype(str) + " " + X.y1.astype(str)).fillna("")
        A = pd.read_csv(f, keep_default_na=False)                # student decision 2026-12-11: drop these two groups
        w, h = A.x1 - A.x0, A.y1 - A.y0; strip = ~A.action.str.startswith("none") & (np.maximum(w, h) > STRIP * np.minimum(w, h))
        why = dict(zip(A.id[strip], ["stretched strip after the fix (augmented copy)"] * int(strip.sum())))
        why.update(dict(zip(A.id[A.action.str.startswith("none")], ["black corners, the fix would keep under half"] * int(A.action.str.startswith("none").sum()))))
        m = F["drop"].eq("") & F.id.isin(why); F.loc[m, "drop"] = F.loc[m, "id"].map(why)
    f = os.path.join(RES, "drawing_eye.csv")                    # cut-outs (real animal on plain white): dropped, student decision 2026-12-11
    if os.path.exists(f):
        E = pd.read_csv(f, keep_default_na=False); cut = set(E.id[E.kind.str.startswith("cut-out")])
        m = F["drop"].eq("") & F.id.isin(cut); F.loc[m, "drop"] = "cut-out on a plain background"
    f = os.path.join(RES, "text_decision.csv")                   # added text: student sort 2026-12-11 + blur over 30% (tools/text_clean.py)
    if os.path.exists(f):
        D = pd.read_csv(f); why = {i: "added text (student sort)" for i in D.id[D.decision.eq("drop")]}
        g = os.path.join(RES, "text_clean_v1.json")
        if os.path.exists(g):
            why.update({i: "added text, big caption or paper figure" for i in json.load(open(g))["dropped_blur_over_30pct"]})
        g = os.path.join(RES, "text_recheck.csv")                   # recheck after notebook 11 (2026-12-12)
        if os.path.exists(g):
            G = pd.read_csv(g, keep_default_na=False); why.update({i: "added text (student recheck after notebook 11)" for i in G.id[G.final.str.startswith("drop")]})
        m = F["drop"].eq("") & F.id.isin(why); F.loc[m, "drop"] = F.loc[m, "id"].map(why)
    cols = [c for c in ("black_corners", "grey_share", "fix", "fix_angle", "fix_box") if c in F]
    return F[["id", "source", "label", "dup_group", "split_group", "drop"] + cols + ["rel"]]


def check(F, B):
    """B: pairs from 0.90 up to the rule inside the final list (verify_borderline.csv)."""
    sg = dict(zip(F.id, F.split_group)); inlist = B.a.isin(sg) & B.b.isin(sg)
    split = int(sum(sg[a] != sg[b] for a, b in zip(B.a[inlist], B.b[inlist])))
    n = F.groupby("split_group").size()
    mixed = F[~F.label.str.startswith("no class")].groupby("split_group").label.nunique()
    return {"photos": len(F), "project": int(F.source.eq("internal").sum()), "new": int(F.source.ne("internal").sum()),
            "copy_groups_with_two_photos": int(F.dup_group.duplicated().sum()),
            "split_groups": int(len(n)), "split_groups_with_one_photo": int((n == 1).sum()), "largest_split_group": int(n.max()),
            "photos_in_groups_over_20": int(n[n > 20].sum()), "split_groups_with_two_class_names": int((mixed > 1).sum()),
            "dropped": F["drop"].ne("").sum().item(), "left": F["drop"].eq("").sum().item(),
            "dropped_per_reason": F.loc[F["drop"].ne(""), "drop"].str.replace(r" \(.*", "", regex=True).value_counts().to_dict(),
            "left_per_class": F[F["drop"].eq("")].label.value_counts().to_dict(),
            "left_per_source_and_class": {k: v for k, v in F[F["drop"].eq("")].groupby("source").label.value_counts().unstack(fill_value=0).T.to_dict().items()},
            "borderline_pairs": len(B), "borderline_pairs_both_in_list": int(inlist.sum()), "borderline_pairs_in_two_split_groups": split}


if __name__ == "__main__":
    T = pd.read_csv(hf("images.csv"), keep_default_na=False); B = pd.read_csv(hf("verify_borderline.csv"), keep_default_na=False)
    F = final_list(T); C = check(F, B)
    F.to_csv(os.path.join(RES, "final_list.csv"), index=False)
    C["frozen"] = {"version": "v1", "date": "2026-12-11", "photos_left": C["left"], "note": "photo list of the dataset stage; change it only with a new version"}
    json.dump(C, open(os.path.join(RES, "final_list_check.json"), "w"), indent=1)
    print(json.dumps(C, indent=1)); print(F.groupby("label").size().to_string())
    K = pd.read_csv(os.path.join(RES, "final_keep.csv"), keep_default_na=False)
    print("new photos here but not in final_keep.csv:", int((~F.id[F.source.ne("internal")].isin(K.id)).sum()))
    print("largest split groups:"); print(F.groupby("split_group").agg(n=("id", "size"), sources=("source", lambda s: ",".join(sorted(set(s)))), labels=("label", lambda s: ",".join(sorted(set(s))))).sort_values("n", ascending=False).head(6).to_string())
