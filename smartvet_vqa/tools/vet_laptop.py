"""Vet check on the student's laptop (vet sitting with the student), gate 1.5: one page, one photo at a time, mouse or keys.

Photos (545 on 2026-12-12, each once): the test split of the photo list v1 + the W photos of bad_photo_check (label looks
wrong) + every photo of a split group that holds two class names. Shown as used (fix + blur of notebook 11), in a random
order (seed 42), with no dataset label and nothing pre-selected (blind diagnosis).

The vet picks: diagnosis (FMD / LSD / Healthy / other disease / cannot say), body part(s), photo quality, and signs of the
chosen parts. Healthy turns the signs off and clears them: only part and quality are needed. "Not cattle" and "Too unclear"
save at once. Signs and wording come from tools/vet_app/config.json (DRAFT sign list).

page  : -> _local/outputs/vet_laptop/vet.html + img/ (answers saved in the browser; button "Download answers" -> vet_answers.csv)
apply : vet_answers.csv -> results/cross_check_v1/vet_laptop_answers.csv (answer + folder label + split + why shown),
        rejected photos -> `drop` in final_list.csv (split cleared), hand blur boxes (HAND_BOX) -> mask_plan.csv (kind text),
        photos where the vet diagnosis differs from the folder label -> vet_laptop_disagree.csv (labels are not changed here)

Round 2 (--round 2, after split v3): the test and external photos the vet has not seen (label_by = folder) -> _local/outputs/vet_laptop_r2;
apply writes vet_laptop_answers_r2.csv, gives kept photos the vet diagnosis (label_by = vet) and drops rejected ones; then run split_v3.py again.

  python tools/vet_laptop.py page [--round 2]
  python tools/vet_laptop.py apply --answers vet_answers.csv [--round 2]
"""
import argparse, json, os, sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from borderline_review import ROOT, RES
from text_check import as_used, frozen

OUT = os.path.join(ROOT, "_local", "outputs", "vet_laptop")
ROUND = 1
CONFIG = os.path.join(ROOT, "tools", "vet_app", "config.json")
SEED = 42
WHY_REJECT = ("vet: rejected at the laptop vet check 2026-12-12 (too unclear to judge; student note: mostly far or unclear "
              "Healthy photos, some copies, some with several animals)")
HAND_BOX = {"img00700": [[0.64, 0.7, 1.0, 1.0]]}   # EuFMD logo missed by OCR (nb10/11) and SIFT (nb12); seen at the vet check


def photo_list():
    L = frozen()
    if ROUND == 2:
        P = L[L.split.isin(["test", "external"]) & L.label_by.eq("folder")].copy(); P["why"] = P.split
        return P.iloc[np.random.default_rng(SEED).permutation(len(P))].reset_index(drop=True)
    W = set(pd.read_csv(os.path.join(RES, "bad_photo_vet.csv")).id)
    g = L.groupby("split_group").label.nunique(); mixed = set(g[g > 1].index)
    L["why"] = ""
    L.loc[L.split_group.isin(mixed), "why"] = "mixed group"
    L.loc[L.id.isin(W), "why"] = L.loc[L.id.isin(W), "why"].where(L.why.eq(""), L.why + "; ") + "label looks wrong"
    L.loc[L.split.eq("test"), "why"] = L.loc[L.split.eq("test"), "why"].where(L.why.eq(""), L.why + "; ") + "test"
    P = L[L.why.ne("")].copy()
    P = P.iloc[np.random.default_rng(SEED).permutation(len(P))].reset_index(drop=True)
    return P


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Vet check</title><style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f1ea;color:#1d1d1b}
header{background:#2f3b2f;color:#fff;padding:8px 14px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header button{background:#e7c873;border:0;padding:7px 11px;border-radius:6px;font-weight:600;cursor:pointer}
main{display:flex;gap:16px;padding:10px;align-items:flex-start}
#left{flex:1;text-align:center}#im{max-width:100%;max-height:82vh;border:1px solid #bbb}
#right{width:430px}h3{margin:10px 0 5px;font-size:15px}
.b{display:inline-block;margin:3px;padding:9px 12px;border:2px solid #8a8577;border-radius:7px;background:#fff;cursor:pointer;font-size:15px;user-select:none}
.b.on{background:#2f3b2f;color:#fff;border-color:#2f3b2f}.b.rej{border-color:#b3261e;color:#b3261e}.b.rej.on{background:#b3261e;color:#fff}
.k{font-size:11px;color:#8a8577;margin-left:4px}.b.on .k{color:#ddd}
#save{display:block;width:100%;margin-top:14px;padding:13px;font-size:17px;font-weight:700;background:#3d7a3d;color:#fff;border:0;border-radius:8px;cursor:pointer}
#save:disabled{background:#aaa;cursor:default}#msg{color:#b3261e;min-height:20px;margin-top:6px}#off{color:#6a665c;font-style:italic}
#st{font-weight:700}
</style></head><body><header><span id="st"></span><span id="n"></span>
<button onclick="go(-1)">&larr; back</button><button onclick="go(1)">next &rarr;</button><button onclick="jump()">first not done</button>
<button onclick="save()">Download answers</button><span id="dl"></span></header>
<main><div id="left"><img id="im"><div id="cap" style="font-size:12px;color:#6a665c"></div></div>
<div id="right">
<h3>1. Diagnosis</h3><div id="dx"></div>
<h3>2. Body part shown</h3><div id="pt"></div>
<h3>3. Photo quality</h3><div id="ql"></div>
<h3>4. Signs seen</h3><div id="sg"></div>
<h3>Or reject the photo</h3><div id="rj"></div>
<button id="save" onclick="commit()">Save &amp; next (Enter)</button><div id="msg"></div>
<p style="font-size:12px;color:#6a665c">Keys: 1 FMD, 2 LSD, 3 Healthy, 4 Other disease, 5 Cannot say; G / F / P quality; Enter save; arrows move.
Answers stay in this browser. Press "Download answers" every 50 photos or so, and at the end.</p></div></main>
<script>
const IDS=__IDS__, C=__CFG__, KEY='vet_laptop_v1';
let A=JSON.parse(localStorage.getItem(KEY)||'{}'), i=0, cur=null, t0=Date.now(), lastDl=+(localStorage.getItem(KEY+'_dl')||0);
const $=id=>document.getElementById(id);
function btn(p,lab,on,cls,fn,key){const b=document.createElement('span');b.className='b'+(cls?' '+cls:'')+(on?' on':'');b.innerHTML=lab+(key?'<span class=k>'+key+'</span>':'');b.onclick=fn;p.appendChild(b)}
function blank(){return {dx:'',parts:[],q:'',signs:[],rej:''}}
function draw(){
 const d=cur;['dx','pt','ql','sg','rj'].forEach(x=>$(x).innerHTML='');
 C.diagnoses.forEach((x,k)=>btn($('dx'),x.label,d.dx==x.id,'',()=>{setDx(x.id)},k+1));
 C.regions.forEach(x=>btn($('pt'),x.label,d.parts.includes(x.id),'',()=>{tog(d.parts,x.id);if(!d.parts.includes(x.id))d.signs=d.signs.filter(s=>!x.signs.includes(s));d.rej='';draw()}));
 C.quality.forEach(x=>btn($('ql'),x.label,d.q==x.id,'',()=>{d.q=x.id;d.rej='';draw()},x.label[0]));
 if(d.dx=='Healthy'){$('sg').innerHTML='<span id=off>Healthy: no signs needed</span>'}
 else{const sh=C.regions.filter(r=>d.parts.includes(r.id)).flatMap(r=>r.signs);
  if(!sh.length)$('sg').innerHTML='<span id=off>Pick a body part to see its signs (signs are optional)</span>';
  sh.forEach(s=>btn($('sg'),C.signs[s],d.signs.includes(s),'',()=>{tog(d.signs,s);draw()}))}
 C.reject.forEach(x=>btn($('rj'),x.label,d.rej==x.id,'rej',()=>{d.rej=x.id;commit()}));
 const m=missing();$('save').disabled=!!m;$('msg').textContent=m}
function tog(a,v){const k=a.indexOf(v);k<0?a.push(v):a.splice(k,1)}
function setDx(v){cur.dx=v;cur.rej='';if(v=='Healthy')cur.signs=[];draw()}
function missing(){const d=cur;if(d.rej)return '';const m=[];if(!d.dx)m.push('diagnosis');if(!d.parts.length)m.push('body part');if(!d.q)m.push('quality');return m.length?'Still needed: '+m.join(', '):''}
function show(){const id=IDS[i];$('im').src='img/'+id+'.jpg';cur=A[id]?JSON.parse(JSON.stringify(A[id])):blank();t0=Date.now();
 $('st').textContent=(i+1)+' / '+IDS.length+(A[id]?'  (done)':'');$('cap').textContent=id;
 const n=Object.keys(A).length;$('n').textContent=n+' done, '+(IDS.length-n)+' left';
 $('dl').textContent=(n-lastDl>=50)?'Please download answers now':'';
 if(i+1<IDS.length)new Image().src='img/'+IDS[i+1]+'.jpg';draw()}
function commit(){if(missing())return;const id=IDS[i];cur.sec=Math.round((Date.now()-t0)/1000)+(A[id]&&A[id].sec||0);cur.at=new Date().toISOString();
 if(cur.rej){cur.dx='';cur.parts=[];cur.q='';cur.signs=[]}
 if(cur.dx=='Healthy')cur.signs=[];
 A[id]=cur;localStorage.setItem(KEY,JSON.stringify(A));const k=IDS.findIndex((x,j)=>j>i&&!A[x]);i=k>=0?k:Math.min(i+1,IDS.length-1);show()}
function go(s){i=Math.max(0,Math.min(IDS.length-1,i+s));show()}
function jump(){const k=IDS.findIndex(id=>!A[id]);if(k>=0){i=k;show()}else alert('All photos done. Download the answers.')}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();
 if(k>='1'&&k<='5'){const x=C.diagnoses[+k-1];if(x)setDx(x.id)}
 else if(k=='g'||k=='f'||k=='p'){cur.q={g:'good',f:'fair',p:'poor'}[k];cur.rej='';draw()}
 else if(k=='enter')commit();else if(k=='arrowright')go(1);else if(k=='arrowleft')go(-1)});
function save(){const q=s=>'"'+String(s).replace(/"/g,'""')+'"';
 const t='id,diagnosis,reject,parts,quality,signs,seconds,saved_at\\n'+IDS.filter(id=>A[id]).map(id=>{const d=A[id];
 return [id,d.dx,d.rej,q(d.parts.join(';')),d.q,q(d.signs.join(';')),d.sec,d.at].join(',')}).join('\\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='vet_answers.csv';a.click();
 lastDl=Object.keys(A).length;localStorage.setItem(KEY+'_dl',lastDl);$('dl').textContent=''}
jump();show();</script></body></html>"""


def page():
    from drawing_check import photos
    from smartvet.data.textmask import blur_boxes
    P = photo_list(); cfg = json.load(open(CONFIG, encoding="utf-8"))
    cfg = {k: cfg[k] for k in ["diagnoses", "regions", "signs", "quality", "reject"]}
    Mp = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False)
    Mp = Mp[Mp.kind == "text"].set_index("id")  # the vet sees no decoy blur: a random box can hide the mouth or the skin
    Ph = photos(); d = os.path.join(OUT, "img"); os.makedirs(d, exist_ok=True); missing = []
    for r in P.itertuples():
        im = as_used(Ph, SimpleNamespace(id=r.id, fix=r.fix, fix_angle=r.fix_angle, fix_box=r.fix_box))
        if im is None: missing.append(r.id); continue
        im = im.convert("RGB")
        if r.id in Mp.index: im = blur_boxes(im, Mp.at[r.id, "boxes"])
        im.thumbnail((1200, 1200)); im.save(os.path.join(d, r.id + ".jpg"), "JPEG", quality=88)
    P = P[~P.id.isin(missing)]
    P[["id", "source", "label", "split", "split_group", "why"]].to_csv(os.path.join(OUT, "photos.csv"), index=False)
    html = PAGE.replace("'vet_laptop_v1'", f"'vet_laptop_v{ROUND}'").replace("__IDS__", json.dumps(P.id.tolist())).replace("__CFG__", json.dumps(cfg, ensure_ascii=False))
    open(os.path.join(OUT, "vet.html"), "w", encoding="utf-8").write(html)
    return P, missing


def apply(answers):
    A = pd.read_csv(answers, keep_default_na=False); P = pd.read_csv(os.path.join(OUT, "photos.csv"))
    assert A.id.is_unique and set(A.id) <= set(P.id), "answers do not match the page photos"
    R = P.merge(A, on="id", how="left").fillna({"diagnosis": "", "reject": ""})
    R["vet"] = R.diagnosis.where(R.reject.eq(""), "reject")
    tag = "" if ROUND == 1 else f"_r{ROUND}"
    R.to_csv(os.path.join(RES, f"vet_laptop_answers{tag}.csv"), index=False)
    D = R[R.diagnosis.ne("") & R.diagnosis.ne(R.label)]
    D[["id", "source", "label", "diagnosis", "quality", "signs", "split", "split_group", "why"]].to_csv(os.path.join(RES, f"vet_laptop_disagree{tag}.csv"), index=False)
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False)
    gone = set(R.id[R.reject.ne("")]); m = F.id.isin(gone) & F["drop"].eq("")
    F.loc[m, "drop"] = WHY_REJECT.replace("2026-12-12", f"round {ROUND}") if ROUND > 1 else WHY_REJECT; F.loc[m, "split"] = ""
    if ROUND > 1:
        k = R[R.diagnosis.isin(["FMD", "LSD", "Healthy"]) & R.reject.eq("")].set_index("id").diagnosis
        mk = F.id.isin(k.index); F.loc[mk, "label"] = F.loc[mk, "id"].map(k); F.loc[mk, "label_by"] = "vet"
    F.to_csv(os.path.join(RES, "final_list.csv"), index=False)
    M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), keep_default_na=False); sp = F.set_index("id")
    new = [i for i in HAND_BOX if i not in set(M.id) and sp.at[i, "drop"] == ""]
    M = pd.concat([M, pd.DataFrame({"id": new, "split": [sp.at[i, "split"] for i in new], "label": [sp.at[i, "label"] for i in new],
                                    "kind": "text", "template": "", "boxes": [json.dumps(HAND_BOX[i]) for i in new]})])
    M.to_csv(os.path.join(RES, "mask_plan.csv"), index=False)
    return R, D, int(m.sum()), new


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True); sub.add_parser("page")
    a = sub.add_parser("apply"); a.add_argument("--answers", required=True)
    for q in sub.choices.values():
        q.add_argument("--round", type=int, default=1, choices=[1, 2])
    x = ap.parse_args()
    ROUND = x.round
    if ROUND > 1:
        OUT = OUT + f"_r{ROUND}"
    if x.cmd == "apply":
        R, D, n, new = apply(x.answers)
        print(pd.crosstab(R.label, R.vet, margins=True)); print("dropped:", n, "| disagree:", len(D), "| hand blur added:", new)
        sys.exit()
    P, miss = page()
    print("photos:", len(P), "| not found:", len(miss), "|", P.label.value_counts().to_dict())
    print("why:", P.why.value_counts().to_dict())
    print("open:", os.path.join(OUT, "vet.html"))
