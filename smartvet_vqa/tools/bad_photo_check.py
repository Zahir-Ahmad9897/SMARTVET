"""Gate 1.5, part 1: bad photos found with the notebook 14 detector (no new Kaggle run).

Suspects (from results/background_check_v1/masks.csv, Mask R-CNN COCO, score >= 0.5):
  1. Healthy photos where no animal was found (non-cattle pictures were seen in Healthy before)
  2. photos of any class where the best animal was called horse or sheep
Close-ups of FMD and LSD with no animal found are expected (mouth, hoof, skin) and are not shown.

page  : suspects one at a time, as used (fix + blur of notebook 11), with label, source and what the detector said
        -> _local/outputs/bad_photo_check/bad.html (answers: bad_photo_check.csv)
        keys: K = fine, keep | N = not cattle | C = collage / multi-panel figure | D = not a real photo (drawing, cut-out, advert)
              W = cattle, but the label looks wrong (to the vet, not dropped) | U = unsure (to the vet, not dropped)
apply : -> results/cross_check_v1/bad_photo_decision.csv; N / C / D -> `drop` in final_list.csv (split cleared);
        W / U -> results/cross_check_v1/bad_photo_vet.csv (the student's eye is not a diagnosis: only the vet decides the label)

  python tools/bad_photo_check.py page
  python tools/bad_photo_check.py apply --answers <bad_photo_check.csv>
"""
import argparse, json, os, sys
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from borderline_review import ROOT, RES
from text_check import as_used, frozen

OUT = os.path.join(ROOT, "_local", "outputs", "bad_photo_check")
MASKS = os.path.join(ROOT, "results", "background_check_v1", "masks.csv")
WHY = {"notcattle": "not cattle (student: bad photo check)",
       "collage": "collage or multi-panel figure (student: bad photo check)",
       "notphoto": "not a real photo (student: bad photo check)"}
TO_VET = {"wrong": "label looks wrong (student eye)", "unsure": "unsure (student eye)"}


def suspects():
    M = pd.read_csv(MASKS, keep_default_na=False)
    F = frozen()[["id"]]
    M = M.merge(F, on="id")                                       # only photos still in the list
    a = M.label.eq("Healthy") & M.animal_found.astype(str).isin(["0", "False"])
    b = M.coco_class.isin(["horse", "sheep"])
    M["why_shown"] = ""
    M.loc[b, "why_shown"] = "detector: " + M.coco_class[b] + " " + M.best_score[b].astype(str)
    M.loc[a, "why_shown"] = "Healthy, no animal found"
    S = M[a | b].copy(); S["order"] = (~a[a | b]).astype(int)
    return S.sort_values(["order", "label", "best_score"], ascending=[True, True, False]).reset_index(drop=True)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Bad photo check</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f1ea;color:#1d1d1b}
header{background:#2f3b2f;color:#fff;padding:10px 14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header button{background:#e7c873;border:0;padding:8px 12px;border-radius:6px;font-weight:600;cursor:pointer}
#box{text-align:center;padding:8px}#im{max-width:96vw;max-height:70vh;border:8px solid #bbb;box-sizing:border-box}
#im.keep{border-color:#3d7a3d}#im.wrong,#im.unsure{border-color:#c98a1b}#im.notcattle,#im.collage,#im.notphoto{border-color:#b3261e}
#st{font-size:22px;font-weight:700;margin:6px}#cap{font-size:16px;color:#4a473f}p{margin:6px 14px;color:#4a473f}
</style></head><body><header><b>K keep &nbsp; N not cattle &nbsp; C collage &nbsp; D not a photo &nbsp; W label looks wrong &nbsp; U unsure</b><span id="n"></span>
<button onclick="go(-1)">&larr; back</button><button onclick="go(1)">next &rarr;</button>
<button onclick="jump()">first not seen</button><button onclick="save()">Download answers (CSV)</button></header>
<p>K = a real photo of cattle, label fine. N = no cattle (other animal, people, objects). C = several pictures in one (collage, paper figure).
D = drawing, cut-out, advert, screenshot. W = cattle, but the label under the photo looks wrong (goes to the vet, not dropped).
U = not sure (goes to the vet). Close-ups of mouth, hoof or skin are fine (K). Arrow keys move; answers are saved in this browser.</p>
<div id="box"><div id="st"></div><img id="im"><div id="cap"></div></div><script>
const IDS=__IDS__, CAP=__CAP__, KEY='bad_photo_check_v1';
const NAME={keep:'KEEP',notcattle:'NOT CATTLE',collage:'COLLAGE',notphoto:'NOT A PHOTO',wrong:'LABEL WRONG?',unsure:'UNSURE'};
const KEYS={k:'keep',n:'notcattle',c:'collage',d:'notphoto',w:'wrong',u:'unsure'};
let A=JSON.parse(localStorage.getItem(KEY)||'{}'), i=0; const im=document.getElementById('im');
function show(){const id=IDS[i];im.src='img/'+id+'.jpg';im.className=A[id]||'';
document.getElementById('st').textContent=(i+1)+' / '+IDS.length+'  -  '+(A[id]?NAME[A[id]]:'not seen');
document.getElementById('cap').textContent=CAP[i];
const v=Object.values(A),c=x=>v.filter(y=>y==x).length;
document.getElementById('n').textContent=v.length+' seen | keep '+c('keep')+' | drop '+(c('notcattle')+c('collage')+c('notphoto'))+' | to vet '+(c('wrong')+c('unsure'));
if(i+1<IDS.length)new Image().src='img/'+IDS[i+1]+'.jpg'}
function mark(d){A[IDS[i]]=d;localStorage.setItem(KEY,JSON.stringify(A));if(i+1<IDS.length)i++;show()}
function go(s){i=Math.max(0,Math.min(IDS.length-1,i+s));show()}
function jump(){const k=IDS.findIndex(id=>!A[id]);if(k>=0){i=k;show()}else alert('All seen. Download the answers.')}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(KEYS[k])mark(KEYS[k]);
else if(k=='arrowright')go(1);else if(k=='arrowleft')go(-1)});
function save(){const t='id,decision,seen\\n'+IDS.map(id=>id+','+(A[id]||'keep')+','+(A[id]?1:0)).join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='bad_photo_check.csv';a.click()}
jump();show();</script></body></html>"""


def page():
    from drawing_check import photos
    from smartvet.data.textmask import blur_boxes
    S = suspects()
    Mp = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False).set_index("id")
    F = frozen().set_index("id"); P = photos(); d = os.path.join(OUT, "img"); os.makedirs(d, exist_ok=True)
    missing = []
    for r in S.itertuples():
        f = F.loc[r.id]; im = as_used(P, SimpleNamespace(id=r.id, fix=f.fix, fix_angle=f.fix_angle, fix_box=f.fix_box))
        if im is None: missing.append(r.id); continue
        im = im.convert("RGB")
        if r.id in Mp.index: im = blur_boxes(im, Mp.at[r.id, "boxes"])
        im.thumbnail((1000, 1000)); im.save(os.path.join(d, r.id + ".jpg"), "JPEG", quality=85)
    S = S[~S.id.isin(missing)]
    cap = [f"{r.id} | label {r.label} | source {r.source} | {r.why_shown}" for r in S.itertuples()]
    open(os.path.join(OUT, "bad.html"), "w", encoding="utf-8").write(PAGE.replace("__IDS__", json.dumps(S.id.tolist())).replace("__CAP__", json.dumps(cap)))
    return S, missing


def apply(answers):
    A = pd.concat([pd.read_csv(f) for f in answers]).drop_duplicates("id", keep="last")
    assert set(A.decision) <= {"keep", *WHY, *TO_VET}, set(A.decision)
    S = suspects()
    D = S[["id", "source", "label", "why_shown"]].merge(A, on="id")
    assert len(D) == len(A), "an answer id is not a suspect photo"
    D.to_csv(os.path.join(RES, "bad_photo_decision.csv"), index=False)
    V = D[D.decision.isin(TO_VET)].assign(note=lambda x: x.decision.map(TO_VET))
    V[["id", "source", "label", "why_shown", "note"]].to_csv(os.path.join(RES, "bad_photo_vet.csv"), index=False)
    path = os.path.join(RES, "final_list.csv"); F = pd.read_csv(path, keep_default_na=False)
    why = dict(zip(D.id[D.decision.isin(WHY)], D.decision[D.decision.isin(WHY)].map(WHY)))
    m = F["drop"].eq("") & F.id.isin(why); F.loc[m, "drop"] = F.loc[m, "id"].map(why); F.loc[m, "split"] = ""
    F.to_csv(path, index=False)
    L = F[F["drop"].eq("")]
    return D, int(m.sum()), len(V), L.groupby(["split", "label"]).size().unstack(fill_value=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("page"); sub.add_parser("apply").add_argument("--answers", nargs="+", required=True)
    x = ap.parse_args()
    if x.cmd == "page":
        S, miss = page(); print("shown:", len(S), "|", S.why_shown.str.split(" ").str[0].value_counts().to_dict(), "| photo not found:", len(miss))
        print("open:", os.path.join(OUT, "bad.html"))
    else:
        D, n, v, C = apply(x.answers)
        print("answered:", len(D), "|", D.decision.value_counts().to_dict(), "| dropped now:", n, "| to the vet:", v)
        print("photos left per split and class:"); print(C.to_string())
