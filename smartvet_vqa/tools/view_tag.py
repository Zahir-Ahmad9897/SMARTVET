"""Body part ("view") of every FMD photo, so the split and the results can be checked per view (mouth / foot).

FMD shows on the mouth and on the feet. If most mouth photos sit in train and most foot photos in test (or the
other way), the test is not fair. The view is not a diagnosis, so the student tags it.

Test and external FMD photos already have the body part from the vet (vet_laptop_answers*.csv, column `parts`).
The page shows only the FMD photos with no vet part (train and val).

page  : one photo at a time, text blur only (no decoy blur) -> _local/outputs/view_tag/view.html (answers: fmd_view.csv)
        keys: M = mouth / nose / tongue | F = foot / hoof | B = both mouth and foot | T = teat / udder
              W = whole animal, no close-up | O = other or cannot say
apply : student tags + vet parts -> results/cross_check_v1/fmd_view.csv (id, view, view_by) and the table view x split

  python tools/view_tag.py page
  python tools/view_tag.py apply --answers <fmd_view.csv>
  python tools/view_tag.py apply            (vet parts only, to see the test and external mix)
"""
import argparse, json, os, sys
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from borderline_review import ROOT, RES
from text_check import as_used

OUT = os.path.join(ROOT, "_local", "outputs", "view_tag")
VIEWS = ["mouth", "foot", "both", "teat", "whole", "other"]


def fmd():
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False)
    return F[F["drop"].eq("") & F.label.eq("FMD")].copy()


def vet_view():
    """id -> view, from the body part the vet tapped (rounds 1 and 2)."""
    A = pd.concat([pd.read_csv(os.path.join(RES, f), keep_default_na=False)
                   for f in ["vet_laptop_answers.csv", "vet_laptop_answers_r2.csv"]]).drop_duplicates("id", keep="last")
    A = A[A.parts.ne("")]
    def one(p):
        p = set(p.split(";"))
        if {"mouth", "feet"} <= p: return "both"
        if "mouth" in p: return "mouth"
        if "feet" in p: return "foot"
        return "other"
    return dict(zip(A.id, A.parts.map(one)))


def to_tag():
    L = fmd(); v = vet_view()
    return L[~L.id.isin(v)].sample(frac=1, random_state=42).reset_index(drop=True)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>FMD view tag</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f1ea;color:#1d1d1b}
header{background:#2f3b2f;color:#fff;padding:10px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header button{background:#e7c873;border:0;padding:8px 12px;border-radius:6px;font-weight:600;cursor:pointer}
#box{text-align:center;padding:8px}#im{max-width:96vw;max-height:70vh;border:8px solid #bbb;box-sizing:border-box}
#im.done{border-color:#3d7a3d}#st{font-size:22px;font-weight:700;margin:6px}#cap{font-size:14px;color:#6a675f}p{margin:6px 14px;color:#4a473f}
</style></head><body><header><b>M mouth &nbsp; F foot &nbsp; B both &nbsp; T teat / udder &nbsp; W whole animal &nbsp; O other</b><span id="n"></span>
<button onclick="go(-1)">&larr; back</button><button onclick="go(1)">next &rarr;</button>
<button onclick="jump()">first not seen</button><button onclick="save()">Download answers (CSV)</button></header>
<p>Which body part does the photo show? M = mouth, nose, tongue, gums. F = foot or hoof. B = mouth and foot both clear in one photo.
T = teat or udder. W = the whole animal or most of it, no close-up. O = something else, or you cannot say.
This is not a diagnosis: only say what part you see. Arrow keys move; answers are saved in this browser.</p>
<div id="box"><div id="st"></div><img id="im"><div id="cap"></div></div><script>
const IDS=__IDS__, KEY='fmd_view_v1';
const NAME={mouth:'MOUTH',foot:'FOOT',both:'BOTH',teat:'TEAT / UDDER',whole:'WHOLE ANIMAL',other:'OTHER'};
const KEYS={m:'mouth',f:'foot',b:'both',t:'teat',w:'whole',o:'other'};
let A=JSON.parse(localStorage.getItem(KEY)||'{}'), i=0; const im=document.getElementById('im');
function show(){const id=IDS[i];im.src='img/'+id+'.jpg';im.className=A[id]?'done':'';
document.getElementById('st').textContent=(i+1)+' / '+IDS.length+'  -  '+(A[id]?NAME[A[id]]:'not seen');
document.getElementById('cap').textContent=id;
const v=Object.values(A);document.getElementById('n').textContent=v.length+' seen | '+Object.keys(NAME).map(x=>x+' '+v.filter(y=>y==x).length).join(' | ');
if(i+1<IDS.length)new Image().src='img/'+IDS[i+1]+'.jpg'}
function mark(d){A[IDS[i]]=d;localStorage.setItem(KEY,JSON.stringify(A));if(i+1<IDS.length)i++;show()}
function go(s){i=Math.max(0,Math.min(IDS.length-1,i+s));show()}
function jump(){const k=IDS.findIndex(id=>!A[id]);if(k>=0){i=k;show()}else alert('All seen. Download the answers.')}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(KEYS[k])mark(KEYS[k]);
else if(k=='arrowright')go(1);else if(k=='arrowleft')go(-1)});
function save(){const t='id,view\\n'+IDS.filter(id=>A[id]).map(id=>id+','+A[id]).join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='fmd_view.csv';a.click()}
jump();show();</script></body></html>"""


def page():
    from drawing_check import photos
    from smartvet.data.textmask import blur_boxes
    S = to_tag()
    Mp = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False)
    Mp = Mp[Mp.kind == "text"].set_index("id")  # no decoy blur: a decoy box could hide the part to tag
    P = photos(); d = os.path.join(OUT, "img"); os.makedirs(d, exist_ok=True); missing = []
    for r in S.itertuples():
        im = as_used(P, SimpleNamespace(id=r.id, fix=r.fix, fix_angle=r.fix_angle, fix_box=r.fix_box))
        if im is None: missing.append(r.id); continue
        im = im.convert("RGB")
        if r.id in Mp.index: im = blur_boxes(im, Mp.at[r.id, "boxes"])
        im.thumbnail((1000, 1000)); im.save(os.path.join(d, r.id + ".jpg"), "JPEG", quality=85)
    S = S[~S.id.isin(missing)]
    open(os.path.join(OUT, "view.html"), "w", encoding="utf-8").write(PAGE.replace("__IDS__", json.dumps(S.id.tolist())))
    return S, missing


def apply(answers):
    L = fmd(); v = vet_view()
    rows = [(i, v[i], "vet") for i in L.id if i in v]
    if answers:
        A = pd.concat([pd.read_csv(f) for f in answers]).drop_duplicates("id", keep="last")
        assert set(A["view"]) <= set(VIEWS), set(A["view"])
        A = A[A.id.isin(L.id) & ~A.id.isin(v)]
        rows += [(r.id, r.view, "student") for r in A.itertuples()]
    V = pd.DataFrame(rows, columns=["id", "view", "view_by"])
    V.to_csv(os.path.join(RES, "fmd_view.csv"), index=False)
    J = L.merge(V, on="id", how="left"); J["view"] = J["view"].fillna("NOT TAGGED")
    return V, pd.crosstab(J.split, J["view"], margins=True), pd.crosstab(J.split, J["view"], normalize="index").round(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("page"); sub.add_parser("apply").add_argument("--answers", nargs="*", default=[])
    x = ap.parse_args()
    if x.cmd == "page":
        S, miss = page(); print("to tag:", len(S), "|", S.split.value_counts().to_dict(), "| photo not found:", len(miss))
        print("open:", os.path.join(OUT, "view.html"))
    else:
        V, C, Sh = apply(x.answers)
        print("tagged:", len(V), "|", V.view_by.value_counts().to_dict())
        print("FMD photos per split and view:"); print(C.to_string()); print("share per split:"); print(Sh.to_string())
