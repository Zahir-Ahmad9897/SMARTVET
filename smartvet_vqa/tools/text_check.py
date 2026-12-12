"""Gate 1.3: text, logos and watermarks on the photos of the frozen list v1 (can leak the class).

The text is read on Kaggle (notebook 10, EasyOCR on two GPUs); this script only prepares its input and reads its result.

upload: the frozen list (rows of final_list.csv with empty `drop`) with the fix of each photo and the photo size the fix
        box was measured on -> HF smartvet-sg-results/nb10_text_check_v1/input/photos.csv
pull  : reads nb10_text_check_v1/text_scan_raw.csv from HF, keeps text boxes with confidence >= 0.5 and 2+ letters or digits
        -> results/cross_check_v1/text_scan.csv (id, source, label, n_boxes, text_frac = share of the picture covered by text
        boxes, words, class_word = a word that names a class or a disease, boxes as JSON)
report: share of photos with text per class and per source, and a shortcut test: a model that sees only the text numbers
        (has_text, text_frac, n_boxes, class_word) predicts the class (5-fold, grouped by split_group, balanced accuracy;
        chance = 0.333) -> results/cross_check_v1/text_report.json
page  : photos with text, boxes drawn in red, for the student: click every photo where the text is put ON the picture
        (watermark, caption, logo, website name), not text on a real thing in the scene (ear tag, sign, bottle)
        -> _local/outputs/text_check/review.html + img/
apply : reads the CSV from the page -> results/cross_check_v1/text_confirmed.csv
sort  : the confirmed photos one at a time, large, for the student: K = keep (the text gets masked), L = drop (slide, video
        thumbnail, advert, not cattle) -> _local/outputs/text_check/sort.html + big/
decide: reads the CSV from the sort page -> results/cross_check_v1/text_decision.csv (id, decision keep / drop, seen)

  python tools/text_check.py upload
  (run notebook 10 on Kaggle)
  python tools/text_check.py pull
  python tools/text_check.py report
  python tools/text_check.py page
  python tools/text_check.py apply --answers <text_answers.csv>
  python tools/text_check.py sort
  python tools/text_check.py decide --answers <text_sort.csv>

OCR misses logos without letters and can read patterns as letters; a person decides on the page.
"""
import argparse, json, os, re, sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from borderline_review import ROOT, RES
from drawing_check import photos
from photo_fix import full

OUT = os.path.join(ROOT, "_local", "outputs", "text_check")
SCAN = os.path.join(RES, "text_scan.csv")
HF_REPO, HF_DIR = "zahir9897/smartvet-sg-results", "nb10_text_check_v1"
MIN_CONF, MIN_CHARS = 0.5, 2          # keep a text box with confidence >= 0.5 and 2+ letters or digits
CLASS_WORD = re.compile(r"fmd|foot|mouth|aphth|lsd|lumpy|skin|nodul|capripox|healthy|normal|disease|virus|infect|lesion|vaccin|outbreak", re.I)


def frozen():
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False)
    return F[F["drop"].eq("")].reset_index(drop=True)


def as_used(P, r):
    """The photo as it will be used: turned by fix_angle and cut to fix_box when the row has a fix."""
    from PIL import Image
    im = full(P, r.id)
    if im is not None and r.fix:
        a = float(r.fix_angle); im = im.rotate(a, expand=True, resample=Image.BICUBIC) if a else im
        im = im.crop(tuple(int(v) for v in r.fix_box.split()))
    return im


def api():
    from dotenv import load_dotenv
    from huggingface_hub import HfApi
    load_dotenv(os.path.join(ROOT, ".env"))
    return HfApi(token=os.environ["HF_TOKEN"])


def upload():
    L = frozen()
    C = pd.read_csv(os.path.join(RES, "photo_fix.csv"), keep_default_na=False).set_index("id")
    for c, k in [("fix_w", "w"), ("fix_h", "h")]:      # whole numbers as text, empty when the photo has no fix
        L[c] = [str(int(float(C.at[i, k]))) if f and i in C.index else "" for i, f in zip(L.id, L.fix)]
    assert not (L.fix.ne("") & L.fix_w.eq("")).any(), "a fixed photo has no size in photo_fix.csv"
    os.makedirs(OUT, exist_ok=True); f = os.path.join(OUT, "photos.csv")
    L[["id", "source", "label", "fix", "fix_angle", "fix_box", "fix_w", "fix_h"]].to_csv(f, index=False)
    api().upload_file(path_or_fileobj=f, path_in_repo=f"{HF_DIR}/input/photos.csv", repo_id=HF_REPO, repo_type="model",
                      commit_message="nb10 input: frozen list v1 with the fix of each photo")
    return L


def boxes_area(boxes, w, h):
    from PIL import Image, ImageDraw
    k = min(1.0, 512 / max(w, h)); M = Image.new("L", (max(1, round(w * k)), max(1, round(h * k))), 0); D = ImageDraw.Draw(M)
    for b in boxes: D.polygon([(x * k, y * k) for x, y in b], fill=255)
    return float((np.asarray(M) > 0).mean())


def pull(hf_dir=HF_DIR, out=SCAN):
    from huggingface_hub import hf_hub_download
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    R = pd.read_csv(hf_hub_download(HF_REPO, f"{hf_dir}/text_scan_raw.csv", repo_type="model", token=os.environ["HF_TOKEN"]), keep_default_na=False)
    rows = []
    for r in R.itertuples():
        if r.w == "" or r.error:
            rows.append((r.id, r.source, r.label, -1, -1.0, "<not read> " + str(r.error), 0, "[]")); continue
        keep = [b for b in json.loads(r.boxes) if b["conf"] >= MIN_CONF and len(re.sub(r"[^0-9A-Za-z]", "", b["text"])) >= MIN_CHARS]
        words = " | ".join(b["text"] for b in keep)
        rows.append((r.id, r.source, r.label, len(keep), round(boxes_area([b["box"] for b in keep], int(float(r.w)), int(float(r.h))), 4) if keep else 0.0,
                     words, int(bool(CLASS_WORD.search(words))), json.dumps([b["box"] for b in keep])))
    S = pd.DataFrame(rows, columns=["id", "source", "label", "n_boxes", "text_frac", "words", "class_word", "boxes"])
    S.to_csv(out, index=False)
    return S


def report(scan=SCAN, out="text_report.json", extra=None):
    """extra: {column: values per id} added to the shortcut features (notebook 11: blurred yes / no)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.metrics import balanced_accuracy_score
    S = pd.read_csv(scan, keep_default_na=False); F = frozen().set_index("id")
    S = S[S.id.isin(F.index) & (S.n_boxes >= 0)].copy(); S["has_text"] = (S.n_boxes > 0).astype(int)
    S["split_group"] = S.id.map(F.split_group)
    per_class = S.groupby("label").agg(photos=("id", "size"), with_text=("has_text", "sum"), class_word=("class_word", "sum"),
                                         text_frac_mean=("text_frac", "mean")).round(4)
    per_class["share_with_text"] = (per_class.with_text / per_class.photos).round(3)
    per_source = S.groupby(["source", "label"]).agg(photos=("id", "size"), with_text=("has_text", "sum"), class_word=("class_word", "sum"))
    feats = ["has_text", "text_frac", "n_boxes", "class_word"]
    for c, v in (extra or {}).items(): S[c] = S.id.map(v).fillna(0).astype(float); feats.append(c)
    X = S[feats].to_numpy(float); y = S.label.to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    pred = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), X, y, cv=cv, groups=S.split_group)
    R = {"photos": len(S), "with_text": int(S.has_text.sum()), "with_class_word": int(S.class_word.sum()),
         "per_class": per_class.reset_index().to_dict("records"),
         "per_source_and_class": per_source.reset_index().to_dict("records"),
         "shortcut_test": {"model": "logistic regression on " + ", ".join(feats), "cv": "5-fold grouped by split_group, seed 42",
                           "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4), "chance": round(1 / S.label.nunique(), 4)},
         "class_words_seen": S.loc[S.class_word == 1, ["id", "label", "words"]].to_dict("records")}
    json.dump(R, open(os.path.join(RES, out), "w"), indent=1)
    return R, per_class, per_source


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Text check</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f1ea;color:#1d1d1b}
header{position:sticky;top:0;background:#2f3b2f;color:#fff;padding:10px 14px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header button{background:#e7c873;border:0;padding:8px 12px;border-radius:6px;font-weight:600}
#g{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:8px;padding:10px}
figure{margin:0}figure img{width:100%;height:230px;object-fit:contain;background:#e6e2d6;border:5px solid transparent;box-sizing:border-box;cursor:pointer}
figure img.bad{border-color:#b3261e}figcaption{font-size:12px;color:#4a473f;overflow-wrap:anywhere}p{margin:10px;color:#6b675c}
</style></head><body><header><b>Click every photo where the text is PUT ON the picture</b><span id="n"></span>
<button onclick="save()">Download answers (CSV)</button></header>
<p>Red boxes = text the program found. Click = red frame = the text was added to the picture (watermark, caption, logo, website name, label of a
paper or a slide). Do nothing when the text is on a real thing in the scene (ear tag, sign, bottle, clothes) or when the program read a pattern as text.
Answers stay in this browser.</p><div id="g"></div><script>
const IDS=__IDS__, CAP=__CAP__, KEY='text_check_v1'; let B=JSON.parse(localStorage.getItem(KEY)||'{}');
const g=document.getElementById('g');
IDS.forEach((id,i)=>{const f=document.createElement('figure'),im=document.createElement('img'),c=document.createElement('figcaption');
im.loading='lazy';im.src='img/'+id+'.jpg';im.className=B[id]?'bad':'';c.textContent=CAP[i];
im.onclick=()=>{if(B[id])delete B[id];else B[id]=1;localStorage.setItem(KEY,JSON.stringify(B));im.className=B[id]?'bad':'';count()};
f.appendChild(im);f.appendChild(c);g.appendChild(f)});
function count(){document.getElementById('n').textContent=Object.keys(B).length+' marked of '+IDS.length+' shown'}
function save(){const t='id,added_text\\n'+IDS.map(id=>id+','+(B[id]?1:0)).join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='text_answers.csv';a.click()}
count();</script></body></html>"""


def page():
    """Photos with text, largest text area first. The class is NOT shown, so the answer does not lean on it."""
    from PIL import ImageDraw
    S = pd.read_csv(SCAN, keep_default_na=False); F = frozen().set_index("id")
    S = S[S.id.isin(F.index) & (S.n_boxes > 0)].sort_values("text_frac", ascending=False)
    P = photos(); os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    for r in S.itertuples():
        f = F.loc[r.id]; im = as_used(P, SimpleNamespace(id=r.id, fix=f.fix, fix_angle=f.fix_angle, fix_box=f.fix_box)); D = ImageDraw.Draw(im)
        for b in json.loads(r.boxes): D.polygon([tuple(p) for p in b], outline=(200, 30, 30), width=max(2, im.width // 200))
        im.thumbnail((460, 460)); im.save(os.path.join(OUT, "img", r.id + ".jpg"), "JPEG", quality=75)
    cap = [w[:90] for w in S.words]
    with open(os.path.join(OUT, "review.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__IDS__", json.dumps(S.id.tolist())).replace("__CAP__", json.dumps(cap)))
    return S


def apply(answers):
    A = pd.concat([pd.read_csv(f) for f in answers]).drop_duplicates("id", keep="last")
    S = pd.read_csv(SCAN, keep_default_na=False)
    C = S[S.id.isin(set(A.id[A.added_text == 1]))][["id", "source", "label", "n_boxes", "text_frac", "words", "class_word", "boxes"]]
    C.to_csv(os.path.join(RES, "text_confirmed.csv"), index=False)
    return A, C


SORT = """<!doctype html><html><head><meta charset="utf-8"><title>Text sort</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f1ea;color:#1d1d1b}
header{background:#2f3b2f;color:#fff;padding:10px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header button{background:#e7c873;border:0;padding:8px 12px;border-radius:6px;font-weight:600;cursor:pointer}
#box{text-align:center;padding:8px}#im{max-width:96vw;max-height:72vh;border:8px solid #bbb;box-sizing:border-box}
#im.keep{border-color:#3d7a3d}#im.drop{border-color:#b3261e}#st{font-size:22px;font-weight:700;margin:6px}
#cap{font-size:13px;color:#4a473f;max-width:90vw;margin:auto;overflow-wrap:anywhere}p{margin:6px 14px;color:#4a473f}
</style></head><body><header><b>K = keep (text gets masked) &nbsp; L = drop</b><span id="n"></span>
<button onclick="go(-1)">&larr; back</button><button onclick="go(1)">next &rarr;</button>
<button onclick="jump()">first not seen</button><button onclick="save()">Download answers (CSV)</button></header>
<p>K = keep: a real cattle photo with a small logo, watermark or caption (the text is covered later). L = drop: a slide, video thumbnail,
advert or poster, text over the animal's body, or the animal is not cattle (pig, sheep, goat, person). Not sure about the animal: L.
Arrow keys move back and forward. Answers stay in this browser.</p>
<div id="box"><div id="st"></div><img id="im"><div id="cap"></div></div><script>
const IDS=__IDS__, CAP=__CAP__, KEY='text_sort_v1'; let A=JSON.parse(localStorage.getItem(KEY)||'{}'), i=0;
const im=document.getElementById('im');
function show(){const id=IDS[i];im.src='big/'+id+'.jpg';im.className=A[id]||'';
document.getElementById('st').textContent=(i+1)+' / '+IDS.length+'  -  '+(A[id]?A[id].toUpperCase():'not seen');
document.getElementById('cap').textContent=CAP[i];
const v=Object.values(A);document.getElementById('n').textContent=v.length+' seen | keep '+v.filter(x=>x=='keep').length+' | drop '+v.filter(x=>x=='drop').length;
if(i+1<IDS.length)new Image().src='big/'+IDS[i+1]+'.jpg'}
function mark(d){A[IDS[i]]=d;localStorage.setItem(KEY,JSON.stringify(A));if(i+1<IDS.length)i++;show()}
function go(s){i=Math.max(0,Math.min(IDS.length-1,i+s));show()}
function jump(){const k=IDS.findIndex(id=>!A[id]);if(k>=0){i=k;show()}else alert('All seen.')}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(k=='k')mark('keep');else if(k=='l')mark('drop');
else if(k=='arrowright')go(1);else if(k=='arrowleft')go(-1)});
function save(){const t='id,decision,seen\\n'+IDS.map(id=>id+','+(A[id]||'keep')+','+(A[id]?1:0)).join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='text_sort.csv';a.click()}
jump();show();</script></body></html>"""


def sort():
    """The confirmed photos one at a time, large, red text boxes drawn, class not shown; largest text area first."""
    from PIL import ImageDraw
    C = pd.read_csv(os.path.join(RES, "text_confirmed.csv"), keep_default_na=False).sort_values("text_frac", ascending=False)
    F = frozen().set_index("id"); P = photos(); os.makedirs(os.path.join(OUT, "big"), exist_ok=True)
    for r in C.itertuples():
        f = F.loc[r.id]; im = as_used(P, SimpleNamespace(id=r.id, fix=f.fix, fix_angle=f.fix_angle, fix_box=f.fix_box)); D = ImageDraw.Draw(im)
        for b in json.loads(r.boxes): D.polygon([tuple(p) for p in b], outline=(200, 30, 30), width=max(2, im.width // 300))
        im.thumbnail((1000, 1000)); im.save(os.path.join(OUT, "big", r.id + ".jpg"), "JPEG", quality=85)
    cap = [w[:160] for w in C.words]
    with open(os.path.join(OUT, "sort.html"), "w", encoding="utf-8") as f:
        f.write(SORT.replace("__IDS__", json.dumps(C.id.tolist())).replace("__CAP__", json.dumps(cap)))
    return C


def decide(answers):
    A = pd.concat([pd.read_csv(f) for f in answers]).drop_duplicates("id", keep="last")
    C = pd.read_csv(os.path.join(RES, "text_confirmed.csv"), keep_default_na=False)
    assert set(A.id) == set(C.id), "the answers do not cover the confirmed photos"
    assert set(A.decision) <= {"keep", "drop"}
    D = C[["id", "source", "label", "text_frac"]].merge(A, on="id")
    D.to_csv(os.path.join(RES, "text_decision.csv"), index=False)
    return D


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ["upload", "pull", "report", "page", "sort"]: sub.add_parser(c)
    for c in ["apply", "decide"]: sub.add_parser(c).add_argument("--answers", nargs="+", required=True)
    x = ap.parse_args()
    if x.cmd == "upload":
        L = upload(); print("uploaded photos.csv:", len(L), "photos |", int(L.fix.ne("").sum()), "with a fix")
    elif x.cmd == "pull":
        S = pull(); print("photos:", len(S), "| with text:", int((S.n_boxes > 0).sum()), "| class word:", int(S.class_word.sum()), "| not read:", int((S.n_boxes < 0).sum()))
    elif x.cmd == "report":
        R, pc, ps = report(); print(pc.to_string()); print(ps[ps.with_text > 0].to_string()); print("shortcut test:", R["shortcut_test"])
    elif x.cmd == "page":
        S = page(); print("shown:", len(S), "| open:", os.path.join(OUT, "review.html"))
    elif x.cmd == "sort":
        C = sort(); print("shown:", len(C), "| open:", os.path.join(OUT, "sort.html"))
    elif x.cmd == "decide":
        D = decide(x.answers); print("seen:", int(D.seen.sum()), "of", len(D)); print(D.groupby(["decision", "label"]).size().to_string())
    else:
        A, C = apply(x.answers); print("shown:", len(A), "| marked added text:", len(C)); print(C.groupby(["source", "label"]).size().to_string())
