"""Collage check (gate 1.5): finds pictures made of several photos in one (collage, multi-panel figure).

A collage has a straight seam: a vertical or horizontal line that runs through the whole picture, where the
pixels on both sides differ. The scan gives every photo a seam score; the student then looks at the most
suspect photos and confirms. Fences, walls and poles also give straight lines, so the score alone decides nothing.

scan  : seam score of every photo of the list (numpy + PIL, CPU, small pictures) -> results/cross_check_v1/collage_scores.csv
page  : the most suspect photos, one at a time -> _local/outputs/collage_check/collage.html (answers: collage_answers.csv)
        keys: K = one photo (keep) | C = collage, several photos in one | T = one photo, but text or a logo is on it | U = unsure
apply : answers -> results/cross_check_v1/collage_decision.csv and the count per split and class (no photo is dropped here)
drop-text : photos answered "text" that have no text blur yet are dropped in final_list.csv (student decision 2026-12-12:
        collages stay in the list, the new text photos go); run tools/split_v3.py after it

  python tools/collage_check.py scan
  python tools/collage_check.py page [--top 800]
  python tools/collage_check.py apply --answers <collage_answers.csv>
  python tools/collage_check.py drop-text
"""
import argparse, json, os, sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from borderline_review import ROOT, RES
from text_check import as_used, frozen

OUT = os.path.join(ROOT, "_local", "outputs", "collage_check")
SCORES = os.path.join(RES, "collage_scores.csv")
SIDE, STEP, EDGE, MARGIN = 256, 18, 2, 0.10   # picture stretched to 256 x 256; a pixel pair "differs" above 18 grey levels; seams nearer than 10 % to the border are not counted


def seam(g):
    """g: grey picture (H x W, float). Best vertical seam: (score, place as share of the width).
    score = share of the rows where the picture jumps at that column, minus the usual share over all columns."""
    d = np.abs(g[:, EDGE:] - g[:, :-EDGE]) > STEP        # rows x columns: jump over 2 pixels (a resized seam is soft)
    frac = d.mean(0); m = int(round(MARGIN * g.shape[1]))
    k = m + int(np.argmax(frac[m:len(frac) - m]))
    return float(frac[k] - np.median(frac)), (k + EDGE / 2) / g.shape[1]


def score(im):
    g = np.asarray(im.convert("L").resize((SIDE, SIDE)), dtype=np.float32)
    v, vx = seam(g); h, hy = seam(g.T)
    return {"v": round(v, 4), "v_at": round(vx, 3), "h": round(h, 4), "h_at": round(hy, 3), "score": round(max(v, h), 4)}


def scan():
    from drawing_check import photos
    L = frozen(); P = photos(); rows = []
    for n, r in enumerate(L.itertuples()):
        im = as_used(P, SimpleNamespace(id=r.id, fix=r.fix, fix_angle=r.fix_angle, fix_box=r.fix_box))
        if im is None: rows.append({"id": r.id, "score": -1}); continue
        rows.append({"id": r.id, **score(im)})
        if n % 500 == 0: print(n, "of", len(L), flush=True)
    S = L[["id", "source", "label", "split"]].merge(pd.DataFrame(rows), on="id").sort_values("score", ascending=False)
    S.to_csv(SCORES, index=False)
    return S


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Collage check</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f1ea;color:#1d1d1b}
header{background:#2f3b2f;color:#fff;padding:10px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header button{background:#e7c873;border:0;padding:8px 12px;border-radius:6px;font-weight:600;cursor:pointer}
#box{text-align:center;padding:8px}#im{max-width:96vw;max-height:70vh;border:8px solid #bbb;box-sizing:border-box}
#im.keep{border-color:#3d7a3d}#im.collage{border-color:#a33}#im.unsure{border-color:#c90}#im.text{border-color:#7a4a9a}
#st{font-size:22px;font-weight:700;margin:6px}#cap{font-size:14px;color:#6a675f}p{margin:6px 14px;color:#4a473f}
</style></head><body><header><b>K one photo (keep) &nbsp; C collage &nbsp; T text or logo &nbsp; U unsure</b><span id="n"></span>
<button onclick="go(-1)">&larr; back</button><button onclick="go(1)">next &rarr;</button>
<button onclick="jump()">first not seen</button><button onclick="save()">Download answers (CSV)</button></header>
<p>Is this picture ONE photo, or several photos put together (a collage, a figure with panels, a before / after pair)?
K = one photo. C = several photos in one picture. T = one photo, but you can read text or see a logo on it (any language). U = you cannot say. A fence, a wall or a pole is not a collage.
The most suspect pictures come first. Arrow keys move; answers are saved in this browser.</p>
<div id="box"><div id="st"></div><img id="im"><div id="cap"></div></div><script>
const IDS=__IDS__, KEY='collage_check_v1';
const NAME={keep:'ONE PHOTO',collage:'COLLAGE',text:'TEXT OR LOGO',unsure:'UNSURE'}, KEYS={k:'keep',c:'collage',t:'text',u:'unsure'};
let A=JSON.parse(localStorage.getItem(KEY)||'{}'), i=0; const im=document.getElementById('im');
function show(){const id=IDS[i];im.src='img/'+id+'.jpg';im.className=A[id]||'';
document.getElementById('st').textContent=(i+1)+' / '+IDS.length+'  -  '+(A[id]?NAME[A[id]]:'not seen');
document.getElementById('cap').textContent=id;
const v=Object.values(A);document.getElementById('n').textContent=v.length+' seen | '+Object.keys(NAME).map(x=>x+' '+v.filter(y=>y==x).length).join(' | ');
if(i+1<IDS.length)new Image().src='img/'+IDS[i+1]+'.jpg'}
function mark(d){A[IDS[i]]=d;localStorage.setItem(KEY,JSON.stringify(A));if(i+1<IDS.length)i++;show()}
function go(s){i=Math.max(0,Math.min(IDS.length-1,i+s));show()}
function jump(){const k=IDS.findIndex(id=>!A[id]);if(k>=0){i=k;show()}else alert('All seen. Download the answers.')}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(KEYS[k])mark(KEYS[k]);
else if(k=='arrowright')go(1);else if(k=='arrowleft')go(-1)});
function save(){const t='id,answer\\n'+IDS.filter(id=>A[id]).map(id=>id+','+A[id]).join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='collage_answers.csv';a.click()}
jump();show();</script></body></html>"""


def page(top):
    from drawing_check import photos
    S = pd.read_csv(SCORES, keep_default_na=False); L = frozen().set_index("id")
    S = S[S.id.isin(L.index) & (S.score >= 0)].head(top)
    P = photos(); d = os.path.join(OUT, "img"); os.makedirs(d, exist_ok=True)
    for i in S.id:
        r = L.loc[i]
        im = as_used(P, SimpleNamespace(id=i, fix=r.fix, fix_angle=r.fix_angle, fix_box=r.fix_box)).convert("RGB")
        im.thumbnail((1000, 1000)); im.save(os.path.join(d, i + ".jpg"), "JPEG", quality=85)
    open(os.path.join(OUT, "collage.html"), "w", encoding="utf-8").write(PAGE.replace("__IDS__", json.dumps(S.id.tolist())))
    return S


WHY_TEXT = "added text or logo (student: collage page)"


def drop_text():
    D = pd.read_csv(os.path.join(RES, "collage_decision.csv"), keep_default_na=False)
    M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False)
    ids = set(D.id[D.answer.eq("text")]) - set(M.id[M.kind.eq("text")])      # a photo with a text blur is already clean
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False)
    m = F["drop"].eq("") & F.id.isin(ids); out = F.loc[m, ["id", "label", "split", "source"]].copy()
    F.loc[m, "drop"] = WHY_TEXT; F.loc[m, "split"] = ""; F.to_csv(os.path.join(RES, "final_list.csv"), index=False)
    return out


def apply(answers):
    A = pd.concat([pd.read_csv(f) for f in answers]).drop_duplicates("id", keep="last")
    assert set(A.answer) <= {"keep", "collage", "text", "unsure"}, set(A.answer)
    S = pd.read_csv(SCORES, keep_default_na=False)
    D = S.merge(A, on="id")[["id", "source", "label", "split", "score", "answer"]]
    D.to_csv(os.path.join(RES, "collage_decision.csv"), index=False)
    return D


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan"); sub.add_parser("page").add_argument("--top", type=int, default=800)
    sub.add_parser("apply").add_argument("--answers", nargs="+", required=True); sub.add_parser("drop-text")
    x = ap.parse_args()
    if x.cmd == "scan":
        S = scan(); print("photos:", len(S), "| not found:", int((S.score < 0).sum()))
        print("score: " + " | ".join(f"over {t}: {int((S.score >= t).sum())}" for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))
        print(S.head(15).to_string(index=False))
    elif x.cmd == "page":
        S = page(x.top); print("on the page:", len(S), "| lowest score:", S.score.min(), "| open:", os.path.join(OUT, "collage.html"))
    elif x.cmd == "drop-text":
        T = drop_text(); print("dropped:", len(T)); print(T.to_string(index=False))
    else:
        D = apply(x.answers); print("answers:", D.answer.value_counts().to_dict())
        print(pd.crosstab([D.split, D.label], D.answer).to_string())
