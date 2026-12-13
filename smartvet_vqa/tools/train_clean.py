"""Hand cleaning of the train and val photos by the student (gate 1.5): photos that are not good for training
(animal too far, many cattle in one photo, unclear, sign cannot be seen) leave the list.

Test and external photos are not shown: the vet already judged them. This is a student check, not a vet check,
and it is not blind (each page shows one class).

  python tools/train_clean.py page                  pages of 100 photos per class (photo as used: fix + text blur), tap = bad
                                                    -> _local/outputs/train_clean/<class>_NN.html + results/cross_check_v1/train_clean_pages.csv
  python tools/train_clean.py site                  after page: one page for all classes (class buttons on top, "Done, next page" at the bottom)
                                                    -> _local/outputs/train_clean/site/index.html + d/<class>_NN.js
  python tools/train_clean.py apply --answers <txt> the texts of the Copy button, pasted one after the other in one file
                                                    -> results/cross_check_v1/train_clean_decision.csv, drops in final_list.csv
The frozen split is not drawn again (a dropped photo only leaves its split).
"""
import base64, io, json, os, re, sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from borderline_review import ROOT, RES

OUT = os.path.join(ROOT, "_local", "outputs", "train_clean")
PAGES = os.path.join(RES, "train_clean_pages.csv")
N, PX, SEED = 100, 320, 42
WHY = "not good for training (student: train clean page; too far, many cattle, unclear or sign not seen)"

HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__KEY__</title><style>
body{margin:0;font-family:sans-serif;background:#222;color:#eee}
#bar{position:sticky;top:0;background:#111;padding:8px;z-index:2;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
button{font-size:16px;padding:8px 14px;background:#e0a030;border:0;border-radius:6px}
#g{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:6px;padding:6px}
.c{position:relative;border:5px solid #444;border-radius:6px;cursor:pointer;background:#000}
.c img{width:100%;display:block;aspect-ratio:1;object-fit:contain}
.c.bad{border-color:#e03030}.c.bad img{opacity:.45}
.c span{position:absolute;left:2px;bottom:2px;font-size:11px;background:#000a;padding:1px 3px}
textarea{width:100%;height:90px;display:none}
</style></head><body>
<div id="bar"><b>__TITLE__</b><span>Tap a photo that is NOT good for training (too far, many cattle, unclear, sign not seen). Tap again to undo.</span>
<span id="n"></span><button id="cp">Copy answers</button><span id="msg"></span></div>
<textarea id="ta"></textarea><div id="g"></div>
<script>
var KEY="__KEY__", C=__CARDS__, bad={};
try{bad=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(bad))}catch(e){}}
function count(){var k=C.filter(function(c){return bad[c[0]]}).length;document.getElementById("n").textContent="bad: "+k+" of "+C.length;return k}
function text(){var ids=C.filter(function(c){return bad[c[0]]}).map(function(c){return c[0]});return KEY+": bad "+ids.length+" of "+C.length+"\\n"+ids.join(",")}
var g=document.getElementById("g");
C.forEach(function(c){var d=document.createElement("div");d.className="c"+(bad[c[0]]?" bad":"");
 d.innerHTML='<img loading="lazy" src="data:image/jpeg;base64,'+c[1]+'"><span>'+c[0]+'</span>';
 d.onclick=function(){if(bad[c[0]])delete bad[c[0]];else bad[c[0]]=1;d.className="c"+(bad[c[0]]?" bad":"");save();count()};g.appendChild(d)});
count();
document.getElementById("cp").onclick=function(){var t=text(),m=document.getElementById("msg"),ta=document.getElementById("ta");
 function fb(){ta.style.display="block";ta.value=t;ta.select();m.textContent="Copy did not work: copy the text in the box by hand."}
 try{navigator.clipboard.writeText(t).then(function(){m.textContent="Copied. Paste it in the chat."},fb)}catch(e){fb()}};
</script></body></html>"""


def kept():
    F = pd.read_csv(os.path.join(RES, "final_list.csv"), dtype=str, keep_default_na=False)
    return F, F[F["drop"].eq("") & F.split.isin(["train", "val"])]


def page():
    from drawing_check import photos
    from text_check import as_used
    from smartvet.data.textmask import blur_boxes
    only = sys.argv[sys.argv.index("--class") + 1] if "--class" in sys.argv else None
    _, L = kept()
    M = pd.read_csv(os.path.join(RES, "mask_plan.csv"), dtype=str, keep_default_na=False)
    box = dict(zip(M.id, M.boxes))
    if os.path.exists(PAGES):                       # pages already made keep their photos
        P = pd.read_csv(PAGES, dtype=str)
    else:
        rng = np.random.default_rng(SEED); rows = []
        for c in ["LSD", "FMD", "Healthy"]:
            ids = sorted(L.id[L.label.eq(c)]); rng.shuffle(ids)
            rows += [(i, c, f"{k // N + 1:02d}") for k, i in enumerate(ids)]
        P = pd.DataFrame(rows, columns=["id", "label", "page"]); P.to_csv(PAGES, index=False)
    os.makedirs(OUT, exist_ok=True); Ph = photos(); row = L.set_index("id"); miss = 0
    for (c, p), G in P.groupby(["label", "page"], sort=True):
        if only and c != only: continue
        cards = []
        for i in G.id:
            if i not in row.index: continue           # left the list since the pages were drawn
            r = row.loc[i]; im = as_used(Ph, SimpleNamespace(id=i, fix=r.fix, fix_angle=r.fix_angle, fix_box=r.fix_box))
            if im is None: miss += 1; continue
            if i in box: im = blur_boxes(im, box[i])
            im = im.convert("RGB"); im.thumbnail((PX, PX)); b = io.BytesIO(); im.save(b, "JPEG", quality=72)
            cards.append([i, base64.b64encode(b.getvalue()).decode()])
        key = f"train_clean {c} {p}"
        h = HTML.replace("__KEY__", key).replace("__TITLE__", f"{c}, page {p}").replace("__CARDS__", json.dumps(cards))
        f = os.path.join(OUT, f"{c}_{p}.html"); open(f, "w", encoding="utf-8").write(h)
        print(f"{c}_{p}.html", len(cards), "photos", round(os.path.getsize(f) / 1e6, 1), "MB", flush=True)
    print("photos not found:", miss)


def apply():
    txt = open(sys.argv[sys.argv.index("--answers") + 1], encoding="utf-8").read()
    P = pd.read_csv(PAGES, dtype=str); P["key"] = "train_clean " + P.label + " " + P.page
    F, L = kept(); bad, seen = set(), []
    for key, k, ids in re.findall(r"(train_clean \w+ \d+): bad (\d+) of \d+[ \t]*\n?([\w,]*)[ \t]*$", txt, flags=re.M):
        ids = [s for s in re.split(r"[,\s]+", ids.strip()) if s]
        assert len(ids) == int(k), f"{key}: the text says {k} but has {len(ids)} ids"
        on = set(P.id[P.key.eq(key)]); assert set(ids) <= on, f"{key}: ids not on this page: {sorted(set(ids) - on)}"
        assert key not in seen, f"{key} pasted twice"; seen.append(key); bad |= set(ids)
    D = P[P.key.isin(seen) & P.id.isin(L.id)].copy()
    D["student"] = D.id.isin(bad).map({True: "bad, dropped", False: "kept"})
    f = os.path.join(RES, "train_clean_decision.csv")
    if os.path.exists(f): D = pd.concat([pd.read_csv(f, dtype=str), D]).drop_duplicates("id", keep="last")
    D.drop(columns="key").to_csv(f, index=False)
    m = F["drop"].eq("") & F.id.isin(bad); F.loc[m, "drop"] = WHY; F.loc[m, "split"] = ""
    F.to_csv(os.path.join(RES, "final_list.csv"), index=False)
    K = F[F["drop"].eq("")]
    print("pages read:", len(seen), "| dropped:", int(m.sum()), "| list now", len(K)); print(pd.crosstab(K.split, K.label).to_string())


SITE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Train photo cleaning</title><style>
body{margin:0;font-family:sans-serif;background:#222;color:#eee}
#bar{position:sticky;top:0;background:#111;padding:8px;z-index:2;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button,select{font-size:16px;padding:8px 12px;border:0;border-radius:6px;background:#555;color:#fff}
button.on{background:#e0a030;color:#000}#cp,#nx{background:#e0a030;color:#000}
#g{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:6px;padding:6px}
.c{position:relative;border:5px solid #444;border-radius:6px;cursor:pointer;background:#000}
.c img{width:100%;display:block;aspect-ratio:1;object-fit:contain}
.c.bad{border-color:#e03030}.c.bad img{opacity:.45}
.c span{position:absolute;left:2px;bottom:2px;font-size:11px;background:#000a;padding:1px 3px}
#foot{padding:16px;text-align:center}#nx{font-size:20px;padding:14px 26px}
textarea{width:100%;height:120px;display:none}#help{padding:4px 8px;font-size:14px}
</style></head><body>
<div id="bar"><span id="cls"></span><select id="pg"></select><span id="n"></span><button id="cp">Copy answers</button><span id="msg"></span></div>
<div id="help">Tap a photo that is NOT good for training (too far, many cattle, unclear, sign not seen). Tap again to undo. At the bottom press "Done, next page". A page counts only after that button.</div>
<textarea id="ta"></textarea><div id="g"></div><div id="foot"><button id="nx">Done, next page</button></div>
<script>
var PAGES=__PAGES__, KEY="train_clean_site_v1", S={bad:{},done:{}}, cur=null, C=[];
try{S=JSON.parse(localStorage.getItem(KEY))||S}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
function $(i){return document.getElementById(i)}
function key(c,p){return "train_clean "+c+" "+p}
function count(){var k=C.filter(function(x){return S.bad[x[0]]}).length,d=Object.keys(S.done).length,t=0;for(var c in PAGES)t+=PAGES[c].length;
 $("n").textContent="bad on this page: "+k+" of "+C.length+" | pages done: "+d+" of "+t}
function bar(){var h="";for(var c in PAGES)h+='<button data-c="'+c+'"'+(cur&&cur[0]==c?' class="on"':'')+'>'+c+'</button> ';$("cls").innerHTML=h;
 Array.prototype.forEach.call($("cls").children,function(b){b.onclick=function(){var c=b.getAttribute("data-c"),p=PAGES[c].filter(function(p){return !S.done[key(c,p)]})[0]||PAGES[c][0];show(c,p)}});
 $("pg").innerHTML=PAGES[cur[0]].map(function(p){return '<option value="'+p+'"'+(p==cur[1]?" selected":"")+'>page '+p+(S.done[key(cur[0],p)]?" (done)":"")+'</option>'}).join("")}
function LOAD(c,p,cards){if(!cur||cur[0]!=c||cur[1]!=p)return;C=cards;S.ids=S.ids||{};S.ids[key(c,p)]=cards.map(function(x){return x[0]});var g=$("g");g.innerHTML="";
 cards.forEach(function(x){var d=document.createElement("div");d.className="c"+(S.bad[x[0]]?" bad":"");
  d.innerHTML='<img src="data:image/jpeg;base64,'+x[1]+'"><span>'+x[0]+'</span>';
  d.onclick=function(){if(S.bad[x[0]])delete S.bad[x[0]];else S.bad[x[0]]=1;d.className="c"+(S.bad[x[0]]?" bad":"");save();count()};g.appendChild(d)});
 count();window.scrollTo(0,0)}
function show(c,p){cur=[c,p];C=[];$("g").innerHTML="<p style='padding:20px'>Loading "+c+" page "+p+" ...</p>";bar();count();
 var s=document.createElement("script");s.src="d/"+c+"_"+p+".js";s.onerror=function(){$("g").innerHTML="<p style='padding:20px'>This page could not be loaded.</p>"};document.body.appendChild(s)}
$("pg").onchange=function(){show(cur[0],$("pg").value)};
$("nx").onclick=function(){if(!C.length)return;S.done[key(cur[0],cur[1])]=1;save();var L=PAGES[cur[0]],i=L.indexOf(cur[1]);
 if(i+1<L.length)show(cur[0],L[i+1]);else{bar();count();$("msg").textContent="Last page of "+cur[0]+". Press Copy answers, or pick another class."}};
function text(){var out=[];for(var c in PAGES)PAGES[c].forEach(function(p){var k=key(c,p);if(!S.done[k])return;var ids=(S.ids[k]||[]),b=ids.filter(function(i){return S.bad[i]});
 out.push(k+": bad "+b.length+" of "+ids.length+"\\n"+b.join(","))});return out.join("\\n")}
$("cp").onclick=function(){var t=text(),m=$("msg"),ta=$("ta");if(!t){m.textContent="No page is done yet.";return}
 function fb(){ta.style.display="block";ta.value=t;ta.select();m.textContent="Copy did not work: copy the text in the box by hand."}
 try{navigator.clipboard.writeText(t).then(function(){m.textContent="Copied. Paste it in the chat."},fb)}catch(e){fb()}};
var c0=Object.keys(PAGES)[0];show(c0,PAGES[c0].filter(function(p){return !S.done[key(c0,p)]})[0]||PAGES[c0][0]);
</script></body></html>"""


def site():
    """One page for all classes: index.html + d/<class>_NN.js (photos of one page), class buttons on top, next page at the bottom."""
    D = os.path.join(OUT, "site", "d"); os.makedirs(D, exist_ok=True); pages = {}
    for f in sorted(os.listdir(OUT)):
        m = re.fullmatch(r"(\w+)_(\d+)\.html", f)
        if not m: continue
        c, p = m.groups(); h = open(os.path.join(OUT, f), encoding="utf-8").read()
        cards = h.split(", C=", 1)[1].split(", bad={};", 1)[0]
        open(os.path.join(D, f"{c}_{p}.js"), "w", encoding="utf-8").write(f'LOAD("{c}","{p}",{cards});')
        pages.setdefault(c, []).append(p)
    pages = {c: pages[c] for c in ["LSD", "FMD", "Healthy"] if c in pages}
    open(os.path.join(OUT, "site", "index.html"), "w", encoding="utf-8").write(SITE.replace("__PAGES__", json.dumps(pages)))
    print({c: len(v) for c, v in pages.items()}, "->", os.path.join(OUT, "site", "index.html"))


if __name__ == "__main__":
    {"page": page, "site": site, "apply": apply}[sys.argv[1]]()
