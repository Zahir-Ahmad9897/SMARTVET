"""Hand check of the copy rule: are the pairs that notebook 08 calls "near" or "similar" copies really copies?

make : sample pairs (by type and similarity band) plus unlinked same-class control pairs, shuffle them, and write one
       HTML page with both photos side by side. The page does not show the type or the similarity (blind check).
score: read the CSV exported from the page and print, per band, how many pairs the reviewer called a copy.

  python tools/pair_review.py make  --frozen <folder with images.csv and pairs.csv> --images <photo folder> --out _local/outputs/pair_review
  python tools/pair_review.py score --key _local/outputs/pair_review/key.csv --answers <pair_answers.csv>

The page holds photos, so keep it out of git (_local/outputs/ is ignored).
"""
import argparse, base64, io, json, os

import numpy as np
import pandas as pd

BANDS = [("similar 0.93-0.95", 0.93, 0.95), ("similar 0.95-0.97", 0.95, 0.97), ("similar 0.97-1.00", 0.97, 1.01)]
ANSWERS = [("copy", "Same photo (copy, also if flipped, rotated, cropped or re-saved)"),
           ("same_scene", "Same animal or scene, but a different shot"),
           ("different", "Different photos"), ("unsure", "Cannot say")]


def sample_pairs(T, P, per_band=20, n_near=20, n_control=20, seed=0):
    """T: image table (row order = pair indices). P: pairs. Returns a shuffled table: pid, i, j, band, sim."""
    rng = np.random.default_rng(seed)
    real = T["kind"].eq("real") if "kind" in T else pd.Series(True, index=T.index)
    ok = (real & T["source"].eq("internal")).to_numpy()
    P = P[ok[P["i"].to_numpy()] & ok[P["j"].to_numpy()]]
    rows = []
    for name, lo, hi in BANDS:
        Q = P[(P["type"] == "similar") & (P["sim"] >= lo) & (P["sim"] < hi)]
        for k in rng.permutation(len(Q))[:per_band]: rows.append((int(Q.iloc[k]["i"]), int(Q.iloc[k]["j"]), name, float(Q.iloc[k]["sim"])))
    Q = P[P["type"] == "near"]
    for k in rng.permutation(len(Q))[:n_near]: rows.append((int(Q.iloc[k]["i"]), int(Q.iloc[k]["j"]), "near (image hash)", float(Q.iloc[k]["sim"]) if pd.notna(Q.iloc[k]["sim"]) else np.nan))
    grp = T["dup_group"].to_numpy(); y = T["disease"].to_numpy(); idx = np.flatnonzero(ok); tries = 0
    while sum(r[2] == "control (not linked)" for r in rows) < n_control and tries < 10000:   # same class, different copy group
        tries += 1; a, b = rng.choice(idx, 2, replace=False)
        if y[a] == y[b] and grp[a] != grp[b]: rows.append((int(a), int(b), "control (not linked)", np.nan))
    R = pd.DataFrame(rows, columns=["i", "j", "band", "sim"]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    R.insert(0, "pid", [f"p{n:03d}" for n in range(len(R))])
    return R


def _thumb(path, px=360):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB"); im.thumbnail((px, px))
    b = io.BytesIO(); im.save(b, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def find_image(folder, iid):
    for sub in ("", "img", "images"):
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            p = os.path.join(folder, sub, iid + ext)
            if os.path.exists(p): return p
    return None


PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pair check</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f1ea;color:#1d1d1b}
header{position:sticky;top:0;background:#2f3b2f;color:#fff;padding:10px 14px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header button{background:#e7c873;border:0;padding:8px 12px;border-radius:6px;font-weight:600}
.p{background:#fff;margin:12px auto;padding:10px;max-width:780px;border-radius:8px;border:2px solid #d9d4c7}
.p.done{border-color:#6c8f5a}.im{display:flex;gap:8px;justify-content:center}.im img{max-width:49%;max-height:360px;object-fit:contain;background:#eee}
.b{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}.b button{flex:1;min-width:150px;padding:10px;border:1px solid #9b9686;border-radius:6px;background:#faf8f2}
.b button.on{background:#6c8f5a;color:#fff;border-color:#6c8f5a}small{color:#6b675c}
</style></head><body><header><b>Are these two photos copies?</b><span id="n"></span><button onclick="save()">Download answers (CSV)</button></header>
<p style="max-width:780px;margin:10px auto;padding:0 10px">Choose one answer for each pair. "Same photo" also covers a flipped, rotated, cropped or re-saved version. Answers stay in this browser until you download them.</p>
<div id="list"></div><script>
const PAIRS=__PAIRS__, OPTS=__OPTS__, KEY='pair_review_v1'; let A=JSON.parse(localStorage.getItem(KEY)||'{}');
function draw(){const L=document.getElementById('list');L.innerHTML='';PAIRS.forEach((p,k)=>{const d=document.createElement('div');d.className='p'+(A[p.pid]?' done':'');
d.innerHTML='<small>Pair '+(k+1)+' of '+PAIRS.length+'</small><div class="im"><img src="'+p.a+'"><img src="'+p.b+'"></div><div class="b">'+
OPTS.map(o=>'<button class="'+(A[p.pid]==o[0]?'on':'')+'" onclick="pick(\\''+p.pid+'\\',\\''+o[0]+'\\')">'+o[1]+'</button>').join('')+'</div>';L.appendChild(d)});
document.getElementById('n').textContent=Object.keys(A).length+' of '+PAIRS.length+' answered'}
function pick(id,v){A[id]=v;localStorage.setItem(KEY,JSON.stringify(A));const y=window.scrollY;draw();window.scrollTo(0,y)}
function save(){const t='pid,answer\\n'+PAIRS.map(p=>p.pid+','+(A[p.pid]||'')).join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='pair_answers.csv';a.click()}
draw();</script></body></html>"""


def make(frozen, images, out, per_band=20, n_near=20, n_control=20, seed=0):
    T = pd.read_csv(os.path.join(frozen, "images.csv"), keep_default_na=False)
    P = pd.read_csv(os.path.join(frozen, "pairs.csv"))
    R = sample_pairs(T, P, per_band, n_near, n_control, seed)
    ids = T["id"].to_numpy(); items = []; keep = []
    for r in R.itertuples():
        a, b = find_image(images, ids[r.i]), find_image(images, ids[r.j])
        if a and b: items.append({"pid": r.pid, "a": _thumb(a), "b": _thumb(b)}); keep.append(True)
        else: keep.append(False)
    R = R[keep].assign(id_i=lambda d: ids[d["i"]], id_j=lambda d: ids[d["j"]])
    os.makedirs(out, exist_ok=True)
    R.to_csv(os.path.join(out, "key.csv"), index=False)
    html = PAGE.replace("__PAIRS__", json.dumps(items)).replace("__OPTS__", json.dumps(ANSWERS))
    with open(os.path.join(out, "pair_review.html"), "w", encoding="utf-8") as f: f.write(html)
    return R


def score(key, answers):
    """Per band: pairs answered, share called a copy, share called copy or same scene (with a Wilson 95% interval)."""
    K = pd.read_csv(key); A = pd.read_csv(answers, keep_default_na=False)
    D = K.merge(A, on="pid", how="left"); D = D[D["answer"].isin([a for a, _ in ANSWERS])]
    def wilson(k, n, z=1.96):
        if n == 0: return (np.nan, np.nan)
        p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return ((c - h) / d, (c + h) / d)
    rows = []
    for band, G in D.groupby("band"):
        G = G[G["answer"] != "unsure"]; n = len(G); c = int((G["answer"] == "copy").sum()); s = int(G["answer"].isin(["copy", "same_scene"]).sum())
        lo, hi = wilson(s, n)
        rows.append({"band": band, "answered": n, "copy": c, "same_scene": s - c, "different": n - s,
                     "share_copy": c / n if n else np.nan, "share_copy_or_same_scene": s / n if n else np.nan, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--frozen", required=True); m.add_argument("--images", required=True); m.add_argument("--out", default="_local/outputs/pair_review")
    m.add_argument("--per-band", type=int, default=20); m.add_argument("--near", type=int, default=20); m.add_argument("--control", type=int, default=20); m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score"); s.add_argument("--key", required=True); s.add_argument("--answers", required=True)
    a = ap.parse_args()
    if a.cmd == "make":
        R = make(a.frozen, a.images, a.out, a.per_band, a.near, a.control, a.seed)
        print("pairs on the page:", len(R)); print(R["band"].value_counts().to_string()); print("open:", os.path.join(a.out, "pair_review.html"))
    else:
        print(score(a.key, a.answers).round(3).to_string(index=False))
