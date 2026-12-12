"""Gate 1.3, last check: the EuFMD logo found by its picture, not by its text (OCR missed the whole logo on img00356).

The search runs on Kaggle (notebook 12: SIFT keypoints + RANSAC on the clean photos of notebook 11); this script prepares
its input and reads its result.

templates: cuts the logo from 3 photos with a full, sharp logo (TEMPLATE_IDS) -> _local/outputs/logo_check/templates/
upload   : templates + the known logo photos (positive control: OCR read EuFMD words on them, plus img00356), photo as used
           (fix applied, no blur) -> HF smartvet-sg-results/nb12_logo_check_v1/input/
pull     : nb12_logo_check_v1/logo_scan_raw.csv -> results/cross_check_v1/logo_scan.csv; prints the hit rate on the known logo
           photos and how many clean photos score at each threshold
page     : clean photos with a logo score >= PAGE_MIN (at least the top PAGE_TOP), as used and blurred like the clean photo,
           the match drawn as a red box, one at a time: K = no logo (keep), B = logo, blur it (keep), L = drop
           -> _local/outputs/logo_check/logo.html (answers: logo_check.csv)
apply    : (decisions ok / blur / blurtext / logo) -> results/cross_check_v1/logo_decision.csv; L -> drop (`drop` = "EuFMD logo (picture check)") in final_list.csv;
           B -> blur box (match box + BLUR_PAD) added to mask_plan.csv as kind text (blur over 30% of the photo = drop, as in
           text_clean), then decoy blurs added per split so every class keeps the same blurred share (seed 42; only adds rows,
           old decoys stay). Then: text_clean.py upload, notebook 11 again, text_clean.py pull + report

  python tools/logo_check.py templates
  python tools/logo_check.py upload
  (run notebook 12 on Kaggle)
  python tools/logo_check.py pull
  python tools/logo_check.py page
  python tools/logo_check.py apply --answers <logo_check.csv>
"""
import argparse, json, os, re, sys
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from borderline_review import ROOT, RES
from text_check import HF_REPO, as_used, frozen, api
from text_clean import EUFMD, MAX_AREA

OUT = os.path.join(ROOT, "_local", "outputs", "logo_check")
HF_DIR = "nb12_logo_check_v1"
TEMPLATE_IDS = ["img00330", "img00347", "img00363"]    # full, sharp logo on 3 different backgrounds (checked by eye)
EXTRA_POS = ["img00356"]                               # full logo, OCR read nothing (found after notebook 11)
PAGE_MIN, PAGE_TOP = 8, 40
WHY = "EuFMD logo (picture check)"
WHY_BIG = "EuFMD logo, blur would cover over 30% of the photo"
BLUR_PAD = 0.02   # added on each side of the match box (shares of width and height)
SEED = 42
# student, 2026-12-12: of the 40 page photos, 1 2 3 4 8 have the logo (blur), 6 = img00137 has a date stamp (blur its text),
# 12 = x02234 has no logo or text (keep as it is), the others no logo. img00134 and img00704: faint logo missed by the picture
# search, found by OCR words below confidence 0.5; their logo box is drawn by hand (checked by eye on the as-used photo).
HAND_BOX = {"img00134": [[0.64, 0.77, 0.99, 0.98]], "img00704": [[0.64, 0.77, 0.99, 0.98]]}


def known_logo():
    S = pd.read_csv(os.path.join(RES, "text_scan.csv"), keep_default_na=False)
    return S[S.words.str.contains(EUFMD) | S.id.isin(EXTRA_POS)].reset_index(drop=True)


def templates():
    from PIL import Image
    from drawing_check import photos
    S = known_logo().set_index("id"); F = pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False).set_index("id")
    P = photos(); d = os.path.join(OUT, "templates"); os.makedirs(d, exist_ok=True)
    for i in TEMPLATE_IDS:
        f = F.loc[i]; im = as_used(P, SimpleNamespace(id=i, fix=f.fix, fix_angle=f.fix_angle, fix_box=f.fix_box)).convert("RGB")
        pts = [q for p in json.loads(S.at[i, "boxes"]) for q in p]; xs = [q[0] for q in pts]; ys = [q[1] for q in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); h = y1 - y0; w = x1 - x0   # OCR boxes = the two text lines;
        c = im.crop((max(0, x0 - 0.05 * w), max(0, y0 - 2.5 * h), min(im.width, x1 + 0.05 * w), min(im.height, y1 + 0.3 * h)))  # big letters above
        c.thumbnail((600, 600), Image.LANCZOS); c.save(os.path.join(d, i + ".png"))
    return d


def upload():
    """Known logo photos with their fix (from the notebook 10 input, which holds the whole list v1 of 4,988) + templates."""
    from huggingface_hub import hf_hub_download
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    L = pd.read_csv(hf_hub_download(HF_REPO, "nb10_text_check_v1/input/photos.csv", repo_type="model", token=os.environ["HF_TOKEN"]), keep_default_na=False)
    K = known_logo(); Q = L[L.id.isin(K.id)].copy(); Q["template"] = Q.id.isin(TEMPLATE_IDS).astype(int)
    assert len(Q) == len(K), "a known logo photo is not in the notebook 10 input"
    d = os.path.join(OUT, "input"); os.makedirs(d, exist_ok=True); Q.to_csv(os.path.join(d, "positives.csv"), index=False)
    a = api()
    a.upload_file(path_or_fileobj=os.path.join(d, "positives.csv"), path_in_repo=f"{HF_DIR}/input/positives.csv", repo_id=HF_REPO, repo_type="model",
                  commit_message="nb12 input: known EuFMD logo photos")
    a.upload_folder(folder_path=os.path.join(OUT, "templates"), path_in_repo=f"{HF_DIR}/input/templates", repo_id=HF_REPO, repo_type="model",
                    commit_message="nb12 input: EuFMD logo templates")
    return Q


def pull():
    from huggingface_hub import hf_hub_download
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    R = pd.read_csv(hf_hub_download(HF_REPO, f"{HF_DIR}/logo_scan_raw.csv", repo_type="model", token=os.environ["HF_TOKEN"]), keep_default_na=False)
    R.to_csv(os.path.join(RES, "logo_scan.csv"), index=False)
    pos = R[R.set.eq("positive") & R.template.eq(0)]; cl = R[R.set.eq("clean")]
    rows = []
    for t in [6, 8, 10, 15, 20]:
        rows.append({"min_inliers": t, "known_logo_found": f"{int((pos.score >= t).sum())} of {len(pos)}",
                     "clean_photos_at_or_above": int((cl.score >= t).sum()),
                     "of_them_text_blurred": int(((cl.score >= t) & cl.blur_kind.eq("text")).sum())})
    return R, pd.DataFrame(rows)


def blur_box(box):
    x0, y0, x1, y1 = json.loads(box)
    return [round(max(0, x0 - BLUR_PAD), 4), round(max(0, y0 - BLUR_PAD), 4), round(min(1, x1 + BLUR_PAD), 4), round(min(1, y1 + BLUR_PAD), 4)]


def blur_area(box):
    x0, y0, x1, y1 = blur_box(box)
    return (x1 - x0) * (y1 - y0)


LOGO_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Logo check</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f1ea;color:#1d1d1b}
header{background:#2f3b2f;color:#fff;padding:10px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header button{background:#e7c873;border:0;padding:8px 12px;border-radius:6px;font-weight:600;cursor:pointer}
#box{text-align:center;padding:8px}#im{max-width:96vw;max-height:72vh;border:8px solid #bbb;box-sizing:border-box}
#im.ok{border-color:#3d7a3d}#im.blur{border-color:#c98a1b}#im.logo{border-color:#b3261e}#st{font-size:22px;font-weight:700;margin:6px}
#cap{font-size:14px;color:#4a473f}p{margin:6px 14px;color:#4a473f}
</style></head><body><header><b>K = no logo &nbsp; B = logo, blur it &nbsp; L = drop</b><span id="n"></span>
<button onclick="go(-1)">&larr; back</button><button onclick="go(1)">next &rarr;</button>
<button onclick="jump()">first not seen</button><button onclick="save()">Download answers (CSV)</button></header>
<p>Red box = where the program thinks the EuFMD logo is (green hoof between dark letters "e fmd", small text below).
K = no logo can be seen (keep as it is). B = the logo is there, away from the lesion: the red box gets blurred and the photo stays.
L = drop: the logo or box covers the lesion, or the photo is not useful. A blur over 30% of the photo is dropped anyway. Arrow keys move.</p>
<div id="box"><div id="st"></div><img id="im"><div id="cap"></div></div><script>
const IDS=__IDS__, CAP=__CAP__, KEY='logo_check_v2', NAME={ok:'NO LOGO',blur:'BLUR',logo:'DROP'};
let A=JSON.parse(localStorage.getItem(KEY)||'{}'), i=0; const im=document.getElementById('im');
function show(){const id=IDS[i];im.src='img/'+id+'.jpg';im.className=A[id]||'';
document.getElementById('st').textContent=(i+1)+' / '+IDS.length+'  -  '+(A[id]?NAME[A[id]]:'not seen');
document.getElementById('cap').textContent=CAP[i];
const v=Object.values(A),c=x=>v.filter(y=>y==x).length;
document.getElementById('n').textContent=v.length+' seen | no logo '+c('ok')+' | blur '+c('blur')+' | drop '+c('logo');
if(i+1<IDS.length)new Image().src='img/'+IDS[i+1]+'.jpg'}
function mark(d){A[IDS[i]]=d;localStorage.setItem(KEY,JSON.stringify(A));if(i+1<IDS.length)i++;show()}
function go(s){i=Math.max(0,Math.min(IDS.length-1,i+s));show()}
function jump(){const k=IDS.findIndex(id=>!A[id]);if(k>=0){i=k;show()}else alert('All seen.')}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(k=='k')mark('ok');else if(k=='b')mark('blur');else if(k=='l')mark('logo');
else if(k=='arrowright')go(1);else if(k=='arrowleft')go(-1)});
function save(){const t='id,decision,seen\\n'+IDS.map(id=>id+','+(A[id]||'ok')+','+(A[id]?1:0)).join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='logo_check.csv';a.click()}
jump();show();</script></body></html>"""


def page():
    from PIL import ImageDraw
    from drawing_check import photos
    from smartvet.data.textmask import blur_boxes
    R = pd.read_csv(os.path.join(RES, "logo_scan.csv"), keep_default_na=False); R = R[R.set.eq("clean")].sort_values("score", ascending=False)
    R = R[(R.score >= PAGE_MIN) | (R.reset_index().index < PAGE_TOP)]
    M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False).set_index("id")
    F = frozen().set_index("id"); P = photos(); d = os.path.join(OUT, "img"); os.makedirs(d, exist_ok=True)
    for r in R.itertuples():
        f = F.loc[r.id]; im = as_used(P, SimpleNamespace(id=r.id, fix=f.fix, fix_angle=f.fix_angle, fix_box=f.fix_box)).convert("RGB")
        if r.id in M.index: im = blur_boxes(im, M.at[r.id, "boxes"])
        if r.box:
            x0, y0, x1, y1 = json.loads(r.box)
            ImageDraw.Draw(im).rectangle((x0 * im.width, y0 * im.height, x1 * im.width, y1 * im.height), outline=(200, 30, 30), width=max(3, im.width // 200))
        im.thumbnail((1000, 1000)); im.save(os.path.join(d, r.id + ".jpg"), "JPEG", quality=85)
    cap = [f"score {r.score} | blur would cover {100 * blur_area(r.box):.0f}% of the photo" if r.box else f"score {r.score} | no box" for r in R.itertuples()]
    open(os.path.join(OUT, "logo.html"), "w", encoding="utf-8").write(LOGO_PAGE.replace("__IDS__", json.dumps(R.id.tolist())).replace("__CAP__", json.dumps(cap)))
    return R


def ocr_boxes(ids):
    """All OCR boxes of notebook 11 (any confidence), each as its rectangle + BLUR_PAD, relative. No extra height above:
    the logo's big letters are covered by the match box (score >= 8) or the hand box."""
    from huggingface_hub import hf_hub_download
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    R = pd.read_csv(hf_hub_download(HF_REPO, "nb11_clean_photos_v1/text_scan_raw.csv", repo_type="model", token=os.environ["HF_TOKEN"]),
                    keep_default_na=False).set_index("id")
    out = {}
    for i in ids:
        w, h = float(R.at[i, "w"]), float(R.at[i, "h"])
        out[i] = [[round(max(0, min(q[0] for q in b["box"]) / w - BLUR_PAD), 4), round(max(0, min(q[1] for q in b["box"]) / h - BLUR_PAD), 4),
                   round(min(1, max(q[0] for q in b["box"]) / w + BLUR_PAD), 4), round(min(1, max(q[1] for q in b["box"]) / h + BLUR_PAD), 4)]
                  for b in json.loads(R.at[i, "boxes"] or "[]")]
    return out


def apply(answers):
    """decision: ok = no logo; blur = logo (match box + OCR boxes + hand box); blurtext = text only (OCR boxes + hand box); logo = drop."""
    import numpy as np
    A = pd.concat([pd.read_csv(f) for f in answers]).drop_duplicates("id", keep="last")
    assert set(A.decision) <= {"ok", "blur", "blurtext", "logo"}
    R = pd.read_csv(os.path.join(RES, "logo_scan.csv"), keep_default_na=False)
    D = R[R.set.eq("clean")][["id", "label", "blur_kind", "score", "box"]].merge(A, on="id")
    assert len(D) == len(A), "an answer id is not a clean photo"
    want = D[D.decision.isin(["blur", "blurtext"])]; O = ocr_boxes(dict(zip(want.id, want.decision)))
    boxes = {}
    for r in want.itertuples():
        b = ([blur_box(r.box)] if r.decision == "blur" and r.box and r.score >= PAGE_MIN else []) + O.get(r.id, []) + HAND_BOX.get(r.id, [])
        assert b, f"{r.id}: nothing to blur"                  # match box only at score >= 8 (below it the box is often a chance match)
        boxes[r.id] = [[min(x[0] for x in b), min(x[1] for x in b), max(x[2] for x in b), max(x[3] for x in b)]]   # one rectangle per photo
    from text_clean import area
    D["boxes"] = D.id.map(lambda i: json.dumps(boxes[i]) if i in boxes else "")
    D["blur_area"] = D.id.map(lambda i: round(area(boxes[i]), 4) if i in boxes else 0.0)
    D["final"] = np.where(D.decision.eq("logo"), "drop", np.where(D.decision.eq("ok"), "keep",
                 np.where(D.blur_area > MAX_AREA, "drop (blur over 30%)", "keep, blur")))
    D.to_csv(os.path.join(RES, "logo_decision.csv"), index=False)
    path = os.path.join(RES, "final_list.csv"); F = pd.read_csv(path, keep_default_na=False)
    why = {**{i: WHY for i in D.id[D.final.eq("drop")]}, **{i: WHY_BIG for i in D.id[D.final.eq("drop (blur over 30%)")]}}
    m = F["drop"].eq("") & F.id.isin(why); F.loc[m, "drop"] = F.loc[m, "id"].map(why); F.loc[m, "split"] = ""
    F.to_csv(path, index=False)
    L = F[F["drop"].eq("")].set_index("id")
    mp = os.path.join(RES, "mask_plan.csv"); M = pd.read_csv(mp, keep_default_na=False)
    M = M[M.id.isin(L.index)]                                   # a dropped photo needs no blur
    new = D[D.final.eq("keep, blur")]
    for r in new.itertuples():
        b = boxes[r.id]
        if r.id in set(M.id):                                   # already blurred (text or decoy): add the new boxes, kind text
            k = M.index[M.id.eq(r.id)][0]; M.at[k, "boxes"] = json.dumps(json.loads(M.at[k, "boxes"]) + b); M.at[k, "kind"] = "text"
        else:
            M.loc[len(M) + 10**6] = [r.id, L.at[r.id, "split"], r.label, "text", "", json.dumps(b)]
    rng = np.random.default_rng(SEED + 12); T = M[M.kind.eq("text")]; added = 0
    L["masked"] = L.index.isin(M.id)
    for s in ["train", "val", "test"]:
        P = L[L.split.eq(s)]; share = P.groupby("label").masked.mean().max()
        for c in sorted(P.label.unique()):
            Q = P[P.label.eq(c)]; need = int(round(share * len(Q))) - int(Q.masked.sum())
            if need <= 0: continue
            for i in rng.choice(sorted(Q.index[~Q.masked]), size=need, replace=False):
                t = T.iloc[rng.integers(len(T))]
                M.loc[len(M) + 10**6 + added] = [i, s, c, "decoy", t.id, t.boxes]; added += 1
    M = M.reset_index(drop=True); assert not M.id.duplicated().any()
    M.to_csv(mp, index=False)
    L["masked"] = L.index.isin(M.id)
    shares = (L.groupby(["split", "label"]).masked.mean() * 100).round(1).unstack()
    return D, int(m.sum()), len(new), added, shares
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ["templates", "upload", "pull", "page"]: sub.add_parser(c)
    sub.add_parser("apply").add_argument("--answers", nargs="+", required=True)
    x = ap.parse_args()
    if x.cmd == "templates": print("templates in:", templates())
    elif x.cmd == "upload": Q = upload(); print("uploaded:", len(Q), "known logo photos |", int(Q.template.sum()), "templates |", Q.label.value_counts().to_dict())
    elif x.cmd == "pull": R, T = pull(); print(T.to_string(index=False))
    elif x.cmd == "page": R = page(); print("shown:", len(R), "| open:", os.path.join(OUT, "logo.html"))
    elif x.cmd == "apply":
        D, n, b, a, sh = apply(x.answers); print("answered:", len(D), "| dropped:", n, "| logo blurred:", b, "| decoys added:", a); print("blurred share % per split and class:"); print(sh.to_string())
