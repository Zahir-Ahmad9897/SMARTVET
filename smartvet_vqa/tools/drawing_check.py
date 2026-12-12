"""Finds photos that are not real photos (sketch, drawing, cartoon, clip art) in the project photos and the kept new photos.

scan : gives every photo two numbers and writes results/cross_check_v1/drawing_scores.csv
       pixel = how much the picture looks like a drawing (plain white background, flat colour areas, few colours)
       seed  = highest DINOv2 similarity to a known drawing (embeddings of notebook 09, HF emb_upright.npy)
page : writes one HTML page with the most suspect photos (click = not a real photo, download CSV)
       -> _local/outputs/drawing_check/review.html + img/
apply: reads the CSV from the page -> results/cross_check_v1/drawings_confirmed.csv

  python tools/drawing_check.py scan [--seeds x00028 x00194 ...]
  python tools/drawing_check.py page --top 400
  python tools/drawing_check.py apply --answers <drawing_answers.csv>

Both numbers are only a way to sort the photos. A person decides on the page. Runs on a CPU (no torch).
"""
import argparse, base64, io, json, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from borderline_review import ROOT, RES, Photos, hf

OUT = os.path.join(ROOT, "_local", "outputs", "drawing_check")
SEEDS = ["x00028", "x00194"]          # two stock drawings of cows seen in the hand check of 2026-12-11


def photos():
    return Photos([os.path.join(ROOT, "_local", "vet_pack", "images"), os.path.join(ROOT, "_local", "outputs", "vet_app_pack", "src_images")],
                  [os.path.join(ROOT, "_local", "outputs", "cross_check_pack", z) for z in ("pack.zip", "pack2.zip")] + [hf("downloaded_new.zip")])


def load(P, iid, px):
    from PIL import Image, ImageOps
    if iid in P.files: src = P.files[iid]
    elif iid in P.inzip: z, n = P.inzip[iid]; src = io.BytesIO(z.read(n))
    else: return None
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB"); im.thumbnail((px, px))
    return im


def pixel_features(im):
    """white: share of near-white pixels. flat: share of pixels with almost no change to the neighbours.
    top8: share of pixels in the 8 most common colours (16 levels per channel)."""
    a = np.asarray(im, dtype=np.int16); g = a.mean(axis=2)
    white = float((a.min(axis=2) >= 240).mean())
    d = np.maximum(np.abs(np.diff(g, axis=0))[:, :-1], np.abs(np.diff(g, axis=1))[:-1, :])
    flat = float((d < 1.5).mean())
    q = (a // 16).reshape(-1, 3); code = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    cnt = np.sort(np.bincount(code, minlength=4096))[::-1]
    return white, flat, float(cnt[:8].sum() / cnt.sum())


def scan(seeds):
    T = pd.read_csv(hf("images.csv"), keep_default_na=False); E = np.load(hf("emb_upright.npy")).astype(np.float32)
    K = pd.read_csv(os.path.join(RES, "final_keep.csv"), keep_default_na=False)
    use = (T.source.eq("internal") | T.id.isin(set(K.id))).to_numpy()
    s = T.id.isin(seeds).to_numpy(); assert s.sum() == len(seeds), "a seed id is not in images.csv"
    sim = (E @ E[s].T).max(axis=1)
    P = photos(); rows = []
    for i in np.flatnonzero(use):
        im = load(P, T.id[i], 128)
        if im is None: rows.append((T.id[i], T.source[i], T["class"][i], np.nan, np.nan, np.nan, float(sim[i]))); continue
        rows.append((T.id[i], T.source[i], T["class"][i], *pixel_features(im), float(sim[i])))
    D = pd.DataFrame(rows, columns=["id", "source", "class", "white", "flat", "top8", "seed"])
    D["pixel"] = (D.white + D.flat + D.top8) / 3
    D["is_seed"] = D.id.isin(seeds)
    os.makedirs(RES, exist_ok=True); D.round(4).to_csv(os.path.join(RES, "drawing_scores.csv"), index=False)
    return D


def suspects(D, top):
    """Half of the page by the pixel number, half by similarity to a known drawing; the rest filled by the mean rank."""
    D = D.dropna(subset=["pixel"]).copy()
    D["r_pixel"] = D.pixel.rank(ascending=False); D["r_seed"] = D.seed.rank(ascending=False)
    D["rank"] = np.minimum(D.r_pixel, D.r_seed)
    return D.sort_values(["rank", "r_pixel"]).head(top)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Drawing check</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f1ea;color:#1d1d1b}
header{position:sticky;top:0;background:#2f3b2f;color:#fff;padding:10px 14px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header button{background:#e7c873;border:0;padding:8px 12px;border-radius:6px;font-weight:600}
#g{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:8px;padding:10px}
#g img{width:100%;height:170px;object-fit:contain;background:#e6e2d6;border:5px solid transparent;box-sizing:border-box;cursor:pointer}
#g img.bad{border-color:#b3261e;opacity:.75}p{margin:10px;color:#6b675c}
</style></head><body><header><b>Click every picture that is NOT a real cattle photo</b><span id="n"></span>
<button onclick="save()">Download answers (CSV)</button></header>
<p>Click = red frame = not a real photo (sketch, drawing, cartoon, clip art, logo, text page, other animal). Click again to remove. Real photos: do nothing.
The most suspect pictures come first. Answers stay in this browser.</p><div id="g"></div><script>
const IDS=__IDS__, KEY='drawing_check_v1'; let B=JSON.parse(localStorage.getItem(KEY)||'{}');
const g=document.getElementById('g');
IDS.forEach(id=>{const im=document.createElement('img');im.loading='lazy';im.src='img/'+id+'.jpg';im.className=B[id]?'bad':'';
im.onclick=()=>{if(B[id])delete B[id];else B[id]=1;localStorage.setItem(KEY,JSON.stringify(B));im.className=B[id]?'bad':'';count()};g.appendChild(im)});
function count(){document.getElementById('n').textContent=Object.keys(B).length+' marked of '+IDS.length+' shown'}
function save(){const t='id,not_real\\n'+IDS.map(id=>id+','+(B[id]?1:0)).join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='drawing_answers.csv';a.click()}
count();</script></body></html>"""


def page(top):
    D = pd.read_csv(os.path.join(RES, "drawing_scores.csv"), keep_default_na=False, na_values=[""])
    S = suspects(D, top); P = photos(); os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    for iid in S.id:
        load(P, iid, 300).save(os.path.join(OUT, "img", iid + ".jpg"), "JPEG", quality=72)
    with open(os.path.join(OUT, "review.html"), "w", encoding="utf-8") as f: f.write(PAGE.replace("__IDS__", json.dumps(S.id.tolist())))
    return S


def apply(answers):
    A = pd.concat([pd.read_csv(f) for f in answers]).drop_duplicates("id", keep="last")
    D = pd.read_csv(os.path.join(RES, "drawing_scores.csv"), keep_default_na=False, na_values=[""])
    C = D[D.id.isin(set(A.id[A.not_real == 1]))][["id", "source", "class", "pixel", "seed"]]
    C.to_csv(os.path.join(RES, "drawings_confirmed.csv"), index=False)
    return A, C


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan"); s.add_argument("--seeds", nargs="+", default=SEEDS)
    p = sub.add_parser("page"); p.add_argument("--top", type=int, default=400)
    a = sub.add_parser("apply"); a.add_argument("--answers", nargs="+", required=True)
    x = ap.parse_args()
    if x.cmd == "scan":
        D = scan(x.seeds); print("photos:", len(D), "| not opened:", int(D.pixel.isna().sum()))
        print(D[["white", "flat", "top8", "pixel", "seed"]].describe().round(3).loc[["50%", "75%", "max"]].to_string())
        print("seeds:"); print(D[D.is_seed][["id", "white", "flat", "top8", "pixel", "seed"]].round(3).to_string(index=False))
    elif x.cmd == "page":
        S = page(x.top); print("shown:", len(S)); print(S.source.value_counts().to_string()); print("open:", os.path.join(OUT, "review.html"))
    else:
        A, C = apply(x.answers); print("shown:", len(A), "| marked not real:", len(C)); print(C.groupby(["source", "class"]).size().to_string())
