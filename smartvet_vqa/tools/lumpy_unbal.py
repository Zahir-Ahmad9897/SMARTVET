"""Source `lumpy_unbal` (folder label LSD, never checked by the vet in train and val).

The student looked at every photo of this source that is still in train or val
(page with all photos, tap = LSD can be seen) and decided 2026-12-13:
photos he picked stay as LSD, all the others leave the list.
This is a student check, not a vet check: `label_by` stays `folder`.

  python tools/lumpy_unbal.py apply --keep x01355,x01359,...
      -> results/cross_check_v1/lumpy_unbal_decision.csv, drops in final_list.csv
The frozen split is not drawn again (a dropped photo only leaves its split).
"""
import os, sys
import pandas as pd

RES = os.path.join(os.path.dirname(__file__), "..", "results", "cross_check_v1")
WHY = "source lumpy_unbal: no LSD seen by the student, or too unclear (student pick page 2026-12-13)"


def apply():
    keep = [s.strip() for s in sys.argv[sys.argv.index("--keep") + 1].split(",") if s.strip()]
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), dtype=str, keep_default_na=False)
    m = F["drop"].eq("") & F.source.eq("lumpy_unbal") & F.split.isin(["train", "val"])
    pool = set(F.id[m])
    bad = [i for i in keep if i not in pool]
    assert not bad, f"picked ids that are not on the page: {bad}"
    assert len(set(keep)) == len(keep), "an id is given twice"
    D = F.loc[m, ["id", "label", "split", "split_group"]].copy()
    D["student_2026-12-13"] = D.id.isin(keep).map({True: "LSD seen, kept", False: "dropped"})
    D.to_csv(os.path.join(RES, "lumpy_unbal_decision.csv"), index=False)
    d = m & ~F.id.isin(keep)
    F.loc[d, "drop"] = WHY; F.loc[d, "split"] = ""
    F.to_csv(os.path.join(RES, "final_list.csv"), index=False)
    L = F[F["drop"].eq("")]
    print("on the page", len(pool), "| kept as LSD", len(keep), "| dropped", int(d.sum()), "| list now", len(L))
    print(pd.crosstab(L.split, L.label).to_string())


if __name__ == "__main__":
    {"apply": apply}[sys.argv[1]]()
