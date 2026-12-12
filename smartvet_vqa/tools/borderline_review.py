"""Hand check of the pairs just below the copy rule (similarity 0.90 to 0.93) in the final photo list of notebook 09.

make : reads verify_borderline.csv from HF (smartvet-sg-results/nb09_cross_check_v1), adds control pairs (two random kept
       photos of one source and class), shuffles, and writes HTML pages with both photos side by side. The pages do not
       show the similarity, the source or the class (blind check). One pair is on the screen at a time; a keyboard key
       (S same photo, A same animal or scene, D or L different, U cannot say) saves the answer and shows the next pair. Default: one file review.html, photos in img/ next to it (keep them together). --per-page N: pages with the photos inside.
score: reads the CSV files exported from the pages and prints how many pairs the reviewer called a copy; photos the
       reviewer marked as "not a real cattle photo" (keys 1, 2, 3) go to results/cross_check_v1/borderline_bad_photos.csv.

  python tools/borderline_review.py make
  python tools/borderline_review.py score --answers <pair_answers_1.csv> <pair_answers_2.csv> ...

Photos come from: _local/outputs/vet_app_pack/src_images and _local/vet_pack/images (project), _local/outputs/cross_check_pack/pack*.zip (local
sources) and HF downloaded_new.zip (Roboflow). The pages hold photos, so they stay in _local/outputs/ (not in git).
"""
import argparse, base64, io, json, os, sys, zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pair_review import ANSWERS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF, DIR = "zahir9897/smartvet-sg-results", "nb09_cross_check_v1"
OUT = os.path.join(ROOT, "_local", "outputs", "borderline_review")
RES = os.path.join(ROOT, "results", "cross_check_v1")


KEYS = {"s": "copy", "a": "same_scene", "d": "different", "l": "different", "u": "unsure"}   # keyboard key -> answer
HINT = {"copy": "S", "same_scene": "A", "different": "D", "unsure": "U"}

# One pair on the screen. A key (or a button) saves the answer and moves to the next pair.
PAGE1 = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pair check __K__</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f1ea;color:#1d1d1b}
header{background:#2f3b2f;color:#fff;padding:10px 14px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header button{background:#e7c873;border:0;padding:8px 12px;border-radius:6px;font-weight:600}
#bar{height:6px;background:#d9d4c7}#fill{height:6px;background:#6c8f5a;width:0}
.im{display:flex;gap:10px;justify-content:center;margin:12px 8px}.im img{max-width:49%;height:62vh;object-fit:contain;background:#e6e2d6;border:5px solid transparent}.im img.bad{border-color:#b3261e}
.b{display:flex;gap:8px;flex-wrap:wrap;max-width:1000px;margin:0 auto;padding:0 8px}
.b button{flex:1;min-width:170px;padding:12px;border:1px solid #9b9686;border-radius:6px;background:#faf8f2;font-size:15px}
.b button.on{background:#6c8f5a;color:#fff;border-color:#6c8f5a}kbd{background:#2f3b2f;color:#fff;border-radius:4px;padding:2px 7px;margin-right:6px}
p{max-width:1000px;margin:10px auto;padding:0 8px;color:#6b675c}#end{display:none;text-align:center;font-size:18px;color:#1d1d1b}
</style></head><body><header><b>Are these two photos copies? Page __K__ of __N__</b><span id="n"></span>
<button onclick="save()">Download answers (CSV)</button></header><div id="bar"><div id="fill"></div></div>
<div class="im"><img id="ia"><img id="ib"></div><div class="b" id="b"></div>
<p id="end">All pairs of this page are answered. Press the yellow button to download the answers.</p>
<p>Keys: <b>S</b> same photo (also flipped, rotated, cropped, re-saved) | <b>A</b> same animal or scene, different shot | <b>D</b> or <b>L</b> different |
<b>U</b> cannot say | <b>Left arrow</b> go back | <b>Right arrow</b> skip.<br>
Not a real cattle photo (sketch, drawing, cartoon, text page, other animal): <b>1</b> marks the left photo, <b>2</b> the right photo, <b>3</b> both (red frame; press again to remove the mark). Then still answer the pair. After a key the next pair comes by itself. Answers stay in this browser.</p>
<script>
const PAIRS=__PAIRS__, OPTS=__OPTS__, KEYS=__KEYS__, HINT=__HINT__, KEY='borderline_v1_page__K__';
let A=JSON.parse(localStorage.getItem(KEY)||'{}'), BAD=JSON.parse(localStorage.getItem(KEY+'_bad')||'{}');
let i=PAIRS.findIndex(p=>!A[p.pid]); if(i<0)i=PAIRS.length-1;
function draw(){const p=PAIRS[i];document.getElementById('ia').src=p.a;document.getElementById('ib').src=p.b;
document.getElementById('b').innerHTML=OPTS.map(o=>'<button class="'+(A[p.pid]==o[0]?'on':'')+'" onclick="pick(\\''+o[0]+'\\')"><kbd>'+HINT[o[0]]+'</kbd>'+o[1]+'</button>').join('');
const f=BAD[p.pid]||'';document.getElementById('ia').className=(f=='left'||f=='both')?'bad':'';document.getElementById('ib').className=(f=='right'||f=='both')?'bad':'';
const done=PAIRS.filter(q=>A[q.pid]).length;document.getElementById('n').textContent='Pair '+(i+1)+' of '+PAIRS.length+' | '+done+' answered';
document.getElementById('fill').style.width=(100*done/PAIRS.length)+'%';document.getElementById('end').style.display=done==PAIRS.length?'block':'none'}
function pre(){const q=PAIRS[i+1];if(q){new Image().src=q.a;new Image().src=q.b}}
function pick(v){A[PAIRS[i].pid]=v;localStorage.setItem(KEY,JSON.stringify(A));if(i<PAIRS.length-1)i++;draw();pre()}
function flag(v){const id=PAIRS[i].pid;if(BAD[id]==v)delete BAD[id];else BAD[id]=v;localStorage.setItem(KEY+'_bad',JSON.stringify(BAD));draw()}
function move(d){i=Math.max(0,Math.min(PAIRS.length-1,i+d));draw()}
document.addEventListener('keydown',e=>{if(e.ctrlKey||e.altKey||e.metaKey)return;const k=e.key.toLowerCase();
if(KEYS[k]){e.preventDefault();pick(KEYS[k])}else if(k=='1'||k=='2'||k=='3'){e.preventDefault();flag({1:'left',2:'right',3:'both'}[k])}else if(k=='arrowleft'||k=='b'){e.preventDefault();move(-1)}else if(k=='arrowright'){e.preventDefault();move(1)}});
function save(){const t='pid,answer,bad\\n'+PAIRS.map(p=>p.pid+','+(A[p.pid]||'')+','+(BAD[p.pid]||'')).join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='pair_answers___K__.csv';a.click()}
draw();pre();</script></body></html>"""


def hf(name):
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download
    load_dotenv(os.path.join(ROOT, ".env"))
    return hf_hub_download(HF, f"{DIR}/{name}", repo_type="model", token=os.environ["HF_TOKEN"])


class Photos:
    """Finds a photo by its id in the project folder or in one of the zips."""
    def __init__(self, folders, zips):
        self.files = {os.path.splitext(f)[0]: os.path.join(d, f) for d in folders if os.path.isdir(d) for f in os.listdir(d)}
        self.zips = [zipfile.ZipFile(z) for z in zips if os.path.exists(z)]
        self.inzip = {os.path.splitext(os.path.basename(n))[0]: (z, n) for z in self.zips for n in z.namelist() if not n.endswith("/")}

    def thumb(self, iid, px=420):
        from PIL import Image, ImageOps
        if iid in self.files: src = self.files[iid]
        elif iid in self.inzip: z, n = self.inzip[iid]; src = io.BytesIO(z.read(n))
        else: return None
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB"); im.thumbnail((px, px))
        b = io.BytesIO(); im.save(b, "JPEG", quality=72)
        return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def build(B, T, n_control=40, seed=0):
    """B: borderline pairs (a, b, sim, ...). T: images.csv of notebook 09. Returns the shuffled key table."""
    rng = np.random.default_rng(seed)
    rows = [(r.a, r.b, "borderline 0.90-0.93", float(r.sim)) for r in B.itertuples()]
    used = set(B.a) | set(B.b)
    K = T[T.id.isin(used)]; grp = dict(zip(T.id, T.dup_group)); tries = 0; n = 0
    while n < n_control and tries < 20000:                      # control: same source and class, not linked, not a listed pair
        tries += 1; G = K.sample(2, random_state=int(rng.integers(1 << 30)))
        a, b = G.id.values
        if G.source.nunique() == 1 and G["class"].nunique() == 1 and grp[a] != grp[b]:
            rows.append((a, b, "control (random pair)", np.nan)); n += 1
    R = pd.DataFrame(rows, columns=["a", "b", "band", "sim"]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    R.insert(0, "pid", [f"b{n:04d}" for n in range(len(R))])
    return R


def make(per_page=0, n_control=40, seed=0):
    B = pd.read_csv(hf("verify_borderline.csv"), keep_default_na=False)
    T = pd.read_csv(hf("images.csv"), keep_default_na=False)
    P = Photos([os.path.join(ROOT, "_local", "vet_pack", "images"), os.path.join(ROOT, "_local", "outputs", "vet_app_pack", "src_images")],
               [os.path.join(ROOT, "_local", "outputs", "cross_check_pack", z) for z in ("pack.zip", "pack2.zip")] + [hf("downloaded_new.zip")])
    R = build(B, T, n_control, seed); os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    items, keep = [], []
    for r in R.itertuples():
        a, b = P.thumb(r.a), P.thumb(r.b)
        keep.append(bool(a and b))
        if a and b and per_page <= 0:                           # one page: photos go to img/ and load one pair at a time
            for side, uri in (("a", a), ("b", b)):
                with open(os.path.join(OUT, "img", f"{r.pid}_{side}.jpg"), "wb") as f: f.write(base64.b64decode(uri.split(",", 1)[1]))
            a, b = f"img/{r.pid}_a.jpg", f"img/{r.pid}_b.jpg"
        if a and b: items.append({"pid": r.pid, "a": a, "b": b})
    R["on_page"] = keep; R["page"] = -1
    one = per_page <= 0; per_page = len(items) if one else per_page
    R.loc[R.on_page, "page"] = np.arange(len(items)) // per_page + 1
    R.to_csv(os.path.join(OUT, "key.csv"), index=False)
    n_pages = (len(items) + per_page - 1) // per_page
    for k in range(n_pages):
        html = (PAGE1.replace("__PAIRS__", json.dumps(items[k * per_page:(k + 1) * per_page])).replace("__OPTS__", json.dumps(ANSWERS))
                .replace("__KEYS__", json.dumps(KEYS)).replace("__HINT__", json.dumps(HINT))
                .replace("__K__", str(k + 1)).replace("__N__", str(n_pages)))
        with open(os.path.join(OUT, "review.html" if one else f"page_{k + 1}.html"), "w", encoding="utf-8") as f: f.write(html)
    return R, n_pages


def score(answers):
    K = pd.read_csv(os.path.join(OUT, "key.csv")); A = pd.concat([pd.read_csv(f, keep_default_na=False) for f in answers])
    if "bad" not in A: A["bad"] = ""
    D = K.merge(A.drop_duplicates("pid", keep="last"), on="pid", how="left"); D["answer"] = D["answer"].fillna(""); D["bad"] = D["bad"].fillna("")
    bad = sorted(set(D.a[D.bad.isin(["left", "both"])]) | set(D.b[D.bad.isin(["right", "both"])]))   # photos marked "not a real cattle photo"
    os.makedirs(RES, exist_ok=True); pd.DataFrame({"id": bad}).to_csv(os.path.join(RES, "borderline_bad_photos.csv"), index=False)
    print("photos marked as not a real cattle photo:", len(bad), "->", os.path.join(RES, "borderline_bad_photos.csv"))
    D = D[D.answer.isin([a for a, _ in ANSWERS])]
    tab = D.groupby(["band", "answer"]).size().unstack(fill_value=0)
    os.makedirs(RES, exist_ok=True)
    D[["pid", "a", "b", "band", "sim", "answer", "bad"]].to_csv(os.path.join(RES, "borderline_answers.csv"), index=False)
    return tab, D


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--per-page", type=int, default=0, help="0 = one page (review.html + img/), else pages with the photos inside"); m.add_argument("--control", type=int, default=40); m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score"); s.add_argument("--answers", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "make":
        R, n = make(a.per_page, a.control, a.seed)
        print("pairs:", len(R), "| on a page:", int(R.on_page.sum()), "| photo missing:", int((~R.on_page).sum()), "| pages:", n)
        print(R[R.on_page].band.value_counts().to_string()); print("open:", os.path.join(OUT, "review.html" if a.per_page <= 0 else "page_1.html"))
    else:
        tab, D = score(a.answers); print(tab.to_string())
        print("answered:", len(D), "| saved:", os.path.join(RES, "borderline_answers.csv"))
