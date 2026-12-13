"""Gate 1.3, last step: act on the student's sort of the 219 photos with added text (results/cross_check_v1/text_decision.csv).

1. Photos marked drop leave the list: `drop` = "added text (student sort)", `split` cleared, in final_list.csv
   (the other photos keep their split v1 part; tools/cross_check_final.py also reads text_decision.csv).
2. Photos marked keep get their text blurred: one rectangle around all OCR boxes of the photo, enlarged by PAD_Y x its
   height above and below and PAD_X x its width left and right (OCR often reads only the small lines of a logo, not the
   big letters or the picture part above them).
3. Decoys (student decision 2026-12-11): the kept text photos are mostly FMD, so a blurred patch could tell FMD. Random
   photos of every class get a blurred patch with the shape and place of a real one (copied from a random kept photo),
   until in each split every class has the same share of blurred photos (the highest share of that split).
-> results/cross_check_v1/mask_plan.csv (id, split, label, kind text/decoy, template, boxes as shares of width and height),
   text_clean_v1.json. The blur itself: smartvet.data.textmask.blur_boxes (used when the clean photos are written).

  python tools/text_clean.py            plan
  python tools/text_clean.py preview    a few photos before / after -> _local/outputs/text_check/masked.html
  python tools/text_clean.py check      all kept text photos blurred, K = text gone / L = still readable -> mask_check.html
  python tools/text_clean.py upload     input of Kaggle notebook 11 (list v1 + split + fix + blur boxes) -> HF nb11_clean_photos_v1/input/photos.csv
  (run notebook 11 on Kaggle: writes the clean photos and reads their text again)
  python tools/text_clean.py pull       its text read -> results/cross_check_v1/text_scan_clean.csv
  python tools/text_clean.py report     text-only shortcut test on the clean photos (+ blurred yes / no as a clue) -> text_report_clean.json
  python tools/text_clean.py recheck    unblurred photos where notebook 11 found text, one at a time: K = keep (text gets blurred), L = drop
                                        -> _local/outputs/text_check/recheck.html (answers: text_recheck.csv)
  python tools/text_clean.py apply-recheck --answers <text_recheck.csv>
                                        drops into final_list.csv, blur rows into mask_plan.csv (kind text) -> text_recheck.csv;
                                        then upload again and run notebook 11 again (do not run the plan again: it would draw new decoys)
"""
import json, os, re, sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from borderline_review import ROOT, RES
from text_check import HF_REPO, HF_DIR, OUT, as_used, frozen, api, pull as text_pull, report as text_report

SEED, PAD_X, PAD_Y = 42, 0.2, 1.0
EUFMD_UP = 2.5     # EuFMD logo: OCR reads the small lines; the big "eufmd" letters sit above them, about 2 x their height
EUFMD = re.compile(r"europ|commission|control of|foot-and|ontrol|oot-and|eofmd|eufmd|eoimd|elfmd|eoid|eord|e fnd", re.I)
MAX_AREA = 0.30   # blur box over 30% of the photo: little is left to learn from, so the photo is dropped (same limit as the phone text rule)
CORNER_W, CORNER_H = 0.36, 0.30
WHY = "added text (student sort)"
WHY_BIG = "added text, big caption or paper figure"


def sizes():
    from huggingface_hub import hf_hub_download
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    R = pd.read_csv(hf_hub_download(HF_REPO, f"{HF_DIR}/text_scan_raw.csv", repo_type="model", token=os.environ["HF_TOKEN"]),
                    keep_default_na=False, usecols=["id", "w", "h"])
    return R.set_index("id")


def rel_boxes(polys, w, h, up=PAD_Y):
    xs = [q[0] for p in polys for q in p]; ys = [q[1] for p in polys for q in p]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); dx, dy = PAD_X * (x1 - x0), y1 - y0
    return [[round(max(0, x0 - dx) / w, 4), round(max(0, y0 - up * dy) / h, 4), round(min(w, x1 + dx) / w, 4), round(min(h, y1 + PAD_Y * dy) / h, 4)]]


def corner(b):
    """Text in the bottom-right corner (where the EuFMD logo sits; OCR often reads only part of it): blur from the text to
    the right and bottom edges, and at least the last CORNER_W of the width and CORNER_H of the height."""
    x0, y0, x1, y1 = b[0]
    if (x0 + x1) / 2 > 0.55 and (y0 + y1) / 2 > 0.65:
        return [[round(min(x0, 1 - CORNER_W), 4), round(min(y0, 1 - CORNER_H), 4), 1.0, 1.0]]
    return b


def area(b):
    return sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in b)


def plan():
    path = os.path.join(RES, "final_list.csv")
    F = pd.read_csv(path, keep_default_na=False)
    D = pd.read_csv(os.path.join(RES, "text_decision.csv"))
    C = pd.read_csv(os.path.join(RES, "text_confirmed.csv"), keep_default_na=False).set_index("id"); S = sizes()
    real = {i: rel_boxes(json.loads(C.at[i, "boxes"]), float(S.at[i, "w"]), float(S.at[i, "h"]),
                         EUFMD_UP if EUFMD.search(C.at[i, "words"]) else PAD_Y) for i in D.id[D.decision.eq("keep")]}
    real = {i: corner(b) for i, b in real.items()}
    big = {i for i, b in real.items() if area(b) > MAX_AREA}
    paper = {"img02616"}                                  # a figure cut from a paper with its caption under it: not a field photo
    big |= paper & set(real)
    drop = set(D.id[D.decision.eq("drop")]); why = {**{i: WHY for i in drop}, **{i: WHY_BIG for i in big}}
    m = F["drop"].eq("") & F.id.isin(why); F.loc[m, "drop"] = F.loc[m, "id"].map(why); F.loc[F["drop"].ne(""), "split"] = ""
    F.to_csv(path, index=False)
    L = F[F["drop"].eq("")].set_index("id")
    assert L.split.ne("").all() and not (set(L.index) & set(why))
    keep = sorted(set(real) - big); real = {i: real[i] for i in keep}
    rows = [(i, L.at[i, "split"], L.at[i, "label"], "text", "", json.dumps(real[i])) for i in keep]
    rng = np.random.default_rng(SEED); tmpl = sorted(real)
    L["masked"] = L.index.isin(keep)
    for s in ["train", "val", "test"]:
        P = L[L.split.eq(s)]; share = P.groupby("label").masked.mean().max()
        for c in sorted(P.label.unique()):
            Q = P[P.label.eq(c)]; need = int(round(share * len(Q))) - int(Q.masked.sum())
            if need <= 0:
                continue
            for i in rng.choice(sorted(Q.index[~Q.masked]), size=need, replace=False):
                t = tmpl[rng.integers(len(tmpl))]
                rows.append((i, s, c, "decoy", t, json.dumps(real[t])))
    M = pd.DataFrame(rows, columns=["id", "split", "label", "kind", "template", "boxes"])
    assert not M.id.duplicated().any()
    M.to_csv(os.path.join(RES, "mask_plan.csv"), index=False)
    n = pd.crosstab(L.split, L.label); b = pd.crosstab(M.split, M.label).reindex_like(n).fillna(0).astype(int)
    R = {"date": "2026-12-11", "seed": SEED, "pad_x": PAD_X, "pad_y": PAD_Y,
         "dropped_added_text": len(drop), "dropped_blur_over_30pct": sorted(big), "max_area": MAX_AREA, "eufmd_up": EUFMD_UP, "photos_left": len(L), "per_split_and_class": n.to_dict("index"),
         "blurred_per_split_and_class": b.to_dict("index"), "blurred_share": (b / n).round(4).to_dict("index"),
         "text": int(M.kind.eq("text").sum()), "decoy": int(M.kind.eq("decoy").sum()),
         "note": "Decoy shapes are copied from real kept text photos (mostly corner logos). Class names UNVERIFIED."}
    json.dump(R, open(os.path.join(RES, "text_clean_v1.json"), "w"), indent=1)
    return R, n, b


def preview(k=8):
    from PIL import Image
    from drawing_check import photos
    from smartvet.data.textmask import blur_boxes
    M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False)
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False).set_index("id")
    rng = np.random.default_rng(1); P = photos(); d = os.path.join(OUT, "masked"); os.makedirs(d, exist_ok=True)
    pick = pd.concat([g.iloc[rng.permutation(len(g))[:k]] for _, g in M.groupby("kind")])
    html = ["<!doctype html><meta charset=utf-8><body style='font-family:Arial;background:#f4f1ea'>"]
    for r in pick.itertuples():
        f = F.loc[r.id]; im = as_used(P, type("R", (), dict(id=r.id, fix=f.fix, fix_angle=f.fix_angle, fix_box=f.fix_box))).convert("RGB")
        two = [im, blur_boxes(im, r.boxes)]
        for t, x in zip(["a", "b"], two):
            x = x.copy(); x.thumbnail((520, 520)); x.save(os.path.join(d, f"{r.id}_{t}.jpg"), quality=85)
        html.append(f"<p>{r.kind} {r.id} ({r.label})<br><img src='masked/{r.id}_a.jpg'> <img src='masked/{r.id}_b.jpg'></p>")
    open(os.path.join(OUT, "masked.html"), "w", encoding="utf-8").write("\n".join(html))
    return len(pick)


def check():
    """All kept text photos, blurred, one at a time: K = text is gone, L = text still readable."""
    from drawing_check import photos
    from smartvet.data.textmask import blur_boxes
    from text_check import SORT
    M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False); M = M[M.kind.eq("text")]
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False).set_index("id")
    P = photos(); d = os.path.join(OUT, "maskcheck"); os.makedirs(d, exist_ok=True)
    for r in M.itertuples():
        f = F.loc[r.id]; im = as_used(P, type("R", (), dict(id=r.id, fix=f.fix, fix_angle=f.fix_angle, fix_box=f.fix_box))).convert("RGB")
        im = blur_boxes(im, r.boxes); im.thumbnail((1000, 1000)); im.save(os.path.join(d, r.id + ".jpg"), quality=85)
    page = (SORT.replace("'big/'", "'maskcheck/'").replace("text_sort_v1", "mask_check_v1").replace("text_sort.csv", "mask_check.csv")
            .replace("K = keep (text gets masked) &nbsp; L = drop", "K = text is gone &nbsp; L = text still readable")
            .replace("'keep'", "'ok'").replace("'drop'", "'bad'").replace("mark('keep')", "mark('ok')").replace("mark('drop')", "mark('bad')")
            .replace("x=>x=='keep'", "x=>x=='ok'").replace("x=>x=='drop'", "x=>x=='bad'")
            .replace("| keep '", "| text gone '").replace("' | drop '", "' | still readable '").replace("#im.keep", "#im.ok").replace("#im.drop", "#im.bad"))
    page = page.replace(page[page.index("<p>K = keep:"):page.index("</p>") + 4],
                        "<p>The text area is blurred. K = no letters or logo can be read any more. L = some text or the logo can still be read. Arrow keys move.</p>")
    open(os.path.join(OUT, "mask_check.html"), "w", encoding="utf-8").write(
        page.replace("__IDS__", json.dumps(M.id.tolist())).replace("__CAP__", json.dumps([""] * len(M))))
    return len(M)


NB11 = "nb11_clean_photos_v1"
SCAN_CLEAN = os.path.join(RES, "text_scan_clean.csv")


def upload():
    """Input of notebook 11: the list v1 with split, fix (and the photo size the fix box was measured on) and blur boxes."""
    L = frozen(); M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False).set_index("id")
    C = pd.read_csv(os.path.join(RES, "photo_fix.csv"), keep_default_na=False).set_index("id")
    for c, k in [("fix_w", "w"), ("fix_h", "h")]:
        L[c] = [str(int(float(C.at[i, k]))) if f and i in C.index else "" for i, f in zip(L.id, L.fix)]
    assert not (L.fix.ne("") & L.fix_w.eq("")).any(), "a fixed photo has no size in photo_fix.csv"
    assert set(M.index) <= set(L.id), "a blur plan photo is not in the list: run python tools/text_clean.py again"
    assert L.split.isin(["train", "val", "test", "external"]).all(), "a photo of the list has no split"
    L["blur_kind"] = L.id.map(M.kind).fillna(""); L["blur_boxes"] = L.id.map(M.boxes).fillna("")
    os.makedirs(OUT, exist_ok=True); f = os.path.join(OUT, "photos_nb11.csv")
    L[["id", "source", "label", "split", "split_group", "fix", "fix_angle", "fix_box", "fix_w", "fix_h", "blur_kind", "blur_boxes"]].to_csv(f, index=False)
    api().upload_file(path_or_fileobj=f, path_in_repo=f"{NB11}/input/photos.csv", repo_id=HF_REPO, repo_type="model",
                      commit_message="nb11 input: list v1 with split, fix and text blur boxes")
    return L


def report_clean():
    M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False)
    return text_report(scan=SCAN_CLEAN, out="text_report_clean.json", extra={"blurred": dict.fromkeys(M.id, 1)})


def recheck():
    """Unblurred photos with text in the notebook 11 read, large, red boxes, class not shown."""
    from PIL import ImageDraw
    from drawing_check import photos
    from text_check import SORT
    S = pd.read_csv(SCAN_CLEAN, keep_default_na=False); M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False)
    S = S[(S.n_boxes > 0) & ~S.id.isin(M.id)].sort_values("text_frac", ascending=False)
    F = frozen().set_index("id"); P = photos(); d = os.path.join(OUT, "recheck"); os.makedirs(d, exist_ok=True)
    for r in S.itertuples():
        f = F.loc[r.id]; im = as_used(P, SimpleNamespace(id=r.id, fix=f.fix, fix_angle=f.fix_angle, fix_box=f.fix_box)).convert("RGB")
        k = min(1.0, 1024 / max(im.size)); D = ImageDraw.Draw(im)      # boxes were read on the clean photo (longest side 1024)
        for bx in json.loads(r.boxes): D.polygon([(x / k, y / k) for x, y in bx], outline=(200, 30, 30), width=max(2, im.width // 300))
        im.thumbnail((1000, 1000)); im.save(os.path.join(d, r.id + ".jpg"), "JPEG", quality=85)
    page = SORT.replace("'big/'", "'recheck/'").replace("text_sort_v1", "text_recheck_v1").replace("text_sort.csv", "text_recheck.csv")
    page = page.replace(page[page.index("<p>K = keep:"):page.index("</p>") + 4],
                        "<p>Red box = text the program found on the clean photo. K = keep the photo (if the text is real, it gets blurred; "
                        "also K when the program read a pattern as letters). L = drop (watermark, website or phone number that cannot be blurred "
                        "well, or not a real cattle photo). Arrow keys move.</p>")
    open(os.path.join(OUT, "recheck.html"), "w", encoding="utf-8").write(
        page.replace("__IDS__", json.dumps(S.id.tolist())).replace("__CAP__", json.dumps([w[:160] for w in S.words])))
    return S


# Recheck 2026-12-12: OCR found only part of the text on these kept photos, so the blur boxes were set by hand on the
# picture (shares of width and height of the photo as used) and checked by eye (Claude). Photos whose blur would cover
# over MAX_AREA are dropped, as in the plan.
RECHECK_BOX = {
    "img04167": [[0.36, 0.86, 0.76, 1.0], [0.92, 0.0, 1.0, 0.09]],   # YouTube channel banner at the bottom + channel logo top right
    "img00205": [[1 - CORNER_W, 1 - CORNER_H, 1.0, 1.0]],            # "P.I.A.D.C." logo bottom right: corner rule
    "x01095": [[0.0, 0.0, 0.32, 1.0]],                                # caption panel "Lumpy skin disease in cattle ..." on the left
}
WHY_RECHECK = "added text (student recheck after notebook 11)"


def apply_recheck(answers):
    A = pd.concat([pd.read_csv(f) for f in answers]).drop_duplicates("id", keep="last")
    S = pd.read_csv(SCAN_CLEAN, keep_default_na=False); M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False)
    want = set(S.id[(S.n_boxes > 0) & ~S.id.isin(M.id)])
    assert set(A.id) == want and set(A.decision) <= {"keep", "drop"}, "the answers do not match the recheck photos"
    assert set(A.id[A.decision.eq("keep")]) <= set(RECHECK_BOX), "a kept photo has no hand box in RECHECK_BOX"
    R = S[S.id.isin(want)][["id", "source", "label", "words"]].merge(A[["id", "decision"]], on="id").rename(columns={"decision": "student"})
    R["boxes"] = R.id.map(lambda i: json.dumps(RECHECK_BOX[i]) if i in RECHECK_BOX else "")
    R["blur_area"] = R.id.map(lambda i: round(area(RECHECK_BOX.get(i, [])), 4))
    R["final"] = np.where(R.student.eq("drop"), "drop", np.where(R.blur_area > MAX_AREA, "drop (blur over 30%)", "keep, blur"))
    R.to_csv(os.path.join(RES, "text_recheck.csv"), index=False)
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False)
    gone = set(R.id[R.final.str.startswith("drop")]); m = F.id.isin(gone) & F["drop"].eq("")
    F.loc[m, "drop"] = WHY_RECHECK; F.loc[m, "split"] = ""; F.to_csv(os.path.join(RES, "final_list.csv"), index=False)
    K = R[R.final.eq("keep, blur")]; sp = F.set_index("id").split
    M = pd.concat([M, pd.DataFrame({"id": K.id, "split": K.id.map(sp), "label": K.label, "kind": "text", "template": "", "boxes": K.boxes})])
    M.to_csv(os.path.join(RES, "mask_plan.csv"), index=False)
    L = F[F["drop"].eq("")]; n = L.groupby(["split", "label"]).size(); b = L[L.id.isin(M.id)].groupby(["split", "label"]).size().reindex(n.index, fill_value=0)
    J = json.load(open(os.path.join(RES, "text_clean_v1.json")))
    J["recheck_2026_12_12"] = {"photos": len(R), "dropped": sorted(gone), "blurred_by_hand_box": K.id.tolist(), "photos_left": len(L),
                               "blurred_share": {f"{s}/{c}": round(float(b[s, c] / n[s, c]), 4) for s, c in n.index},
                               "note": "OCR on the clean photos (notebook 11) found text on 12 unblurred photos; student K/L, hand boxes checked by eye."}
    json.dump(J, open(os.path.join(RES, "text_clean_v1.json"), "w"), indent=1)
    return R, n, b


def prune():
    """Removes the blur rows of photos that left the list (no new decoys are drawn); prints the blurred share per split and class."""
    M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False); L = frozen()
    gone = M[~M.id.isin(L.id)]; M = M[M.id.isin(L.id)]
    M.to_csv(os.path.join(RES, "mask_plan.csv"), index=False)
    n = L.groupby(["split", "label"]).size(); b = L[L.id.isin(M.id)].groupby(["split", "label"]).size().reindex(n.index, fill_value=0)
    return gone.kind.value_counts().to_dict(), len(M), (100 * b / n).round(1).unstack()


if __name__ == "__main__":
    if sys.argv[1:] == ["prune"]:
        g, k, s = prune(); print("removed:", g, "| rows left:", k); print("blurred % per split and class:\n", s); sys.exit()
    if sys.argv[1:2] == ["apply-recheck"]:
        R, n, b = apply_recheck(sys.argv[3:]); print(R[["id", "label", "student", "blur_area", "final"]].to_string())
        print("photos:"); print(n.unstack().to_string()); print("share blurred:"); print((b / n).unstack().round(4).to_string()); sys.exit()
    if sys.argv[1:] == ["recheck"]:
        S = recheck(); print("shown:", len(S), "| open:", os.path.join(OUT, "recheck.html")); sys.exit()
    if sys.argv[1:] == ["upload"]:
        L = upload(); print("uploaded:", len(L), "photos |", int(L.fix.ne("").sum()), "with a fix |", L.blur_kind.replace("", "none").value_counts().to_dict())
        sys.exit()
    if sys.argv[1:] == ["pull"]:
        S = text_pull(hf_dir=NB11, out=SCAN_CLEAN); M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False).set_index("id")
        k = S.id.map(M.kind).fillna("none"); t = S.n_boxes > 0
        print("photos:", len(S), "| with text:", int(t.sum()), "| by blur:", t.groupby(k).sum().to_dict(), "| class word:", int(S.class_word.sum()), "| not read:", int((S.n_boxes < 0).sum()))
        sys.exit()
    if sys.argv[1:] == ["report"]:
        R, pc, ps = report_clean(); print(pc.to_string()); print("shortcut test:", R["shortcut_test"]); sys.exit()
    if sys.argv[1:] == ["check"]:
        print("shown:", check(), "| open:", os.path.join(OUT, "mask_check.html"))
    elif sys.argv[1:] == ["preview"]:
        print("shown:", preview(), "| open:", os.path.join(OUT, "masked.html"))
    else:
        R, n, b = plan()
        print("dropped:", R["dropped_added_text"], "+ blur over 30%:", R["dropped_blur_over_30pct"], "| left:", R["photos_left"], "| text:", R["text"], "| decoy:", R["decoy"])
        print("photos:"); print(n.to_string()); print("blurred:"); print(b.to_string()); print("share:"); print((b / n).round(3).to_string())
