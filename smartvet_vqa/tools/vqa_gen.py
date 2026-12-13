"""VQA generation, stage 2 (three-layer format: configs/cattle/vqa_questions.json).

    python tools/vqa_gen.py pilot      50 val photos for the cost and quality pilot (gate 2.5)
    python tools/vqa_gen.py prompt     prints the fixed prompt a teacher model gets for one photo
    python tools/vqa_gen.py upload     prompt -> HF nb15_vqa_pilot_v1/input/prompt.txt (read by notebook 15)
    python tools/vqa_gen.py claude --model claude-sonnet-5-5 --paid     PAID: the pilot photos through the Claude API
        add --only p01,p02 --min-side 768 for a rerun of some photos sent enlarged -> <model>_min768_rerun.csv
    python tools/vqa_gen.py pull       Qwen answers of notebook 15 -> results/vqa_gen_v1/qwen_answers.csv
    python tools/vqa_gen.py review     blind page to check the answers by eye (gate 2.1) -> _local/outputs/vqa_gen/review.html
    python tools/vqa_gen.py score --answers <csv>     the downloaded answers -> results/vqa_gen_v1/review_answers.csv, review_score.json

The review page shows one photo at a time with what the model said, in plain words, and asks "Is the AI right?":
Y yes / N no / U cannot tell; after N: 1 it says a problem that is not there / 2 it missed a problem / 3 both.
It never shows the class, the source or which model wrote the answer; all *_answers.csv files of results/vqa_gen_v1 are
mixed. The key is _local/outputs/vqa_gen/review_key.csv. This is the student's judgement, not a vet check.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "results" / "cross_check_v1" / "final_list.csv"
QFILE = ROOT / "configs" / "cattle" / "vqa_questions.json"
OUT = ROOT / "results" / "vqa_gen_v1"
SEED, PER_CLASS = 42, {"FMD": 17, "LSD": 17, "Healthy": 16}


def pilot():
    d = pd.read_csv(LIST, dtype=str, keep_default_na=False)
    d = d[(d["drop"] == "") & (d["split"] == "val")]
    rng = np.random.default_rng(SEED)
    d = d.iloc[rng.permutation(len(d))].drop_duplicates("split_group")   # one photo per group
    rows = []
    for cls, n in PER_CLASS.items():
        c = d[d.label == cls].copy()
        c["k"] = c.groupby("source").cumcount()          # round robin over the sources
        rows.append(c.sort_values("k", kind="stable").head(n))
    p = pd.concat(rows).sort_values("id")
    p["pilot_id"] = [f"p{i:02d}" for i in rng.permutation(len(p))]   # neutral name for the teacher
    OUT.mkdir(parents=True, exist_ok=True)
    p[["pilot_id", "id", "label", "label_by", "source"]].sort_values("pilot_id").to_csv(
        OUT / "pilot_photos.csv", index=False)
    print(len(p), "photos ->", OUT / "pilot_photos.csv")
    print(pd.crosstab(p.label, p.source).to_string())


def prompt(show=True):
    q = json.loads(QFILE.read_text(encoding="utf-8"))
    out = ["You are shown one photo of an animal. Answer only from what is visible in this photo.",
           "Do not name a disease.", "Rules:"] + [f"  - {r}" for r in q["rules"]]
    out += ["", "Part 1. Answer yes or no."]
    out += [f"  {k}: {v['question']}" for k, v in q["regions"].items()]
    out += ["", "Part 2. Answer yes, no or cannot tell. Skip a question when its part is not visible."]
    out += [f"  {k} [{' or '.join(v['region'])}]: {v['question']}" for k, v in q["signs"].items()]
    f = q["follow_up"]
    out += ["", "Part 3. For every 'yes' of part 2:", f"  where: {f['where']['question']}",
            f"  extent ({', '.join(f['extent']['signs'])}): {f['extent']['question']} "
            f"{' / '.join(f['extent']['answers'])}",
            "", "Part 4."]
    out += [f"  {k}: {v['question']}" + (f" {' / '.join(v['answers'])}" if "answers" in v else "")
            for k, v in q["context"].items()]
    out += ["", "Return JSON: {\"regions\": {...}, \"signs\": {...}, \"where\": {...}, \"extent\": {...}, "
            "\"context\": {...}}"]
    if show:
        print("\n".join(out))
    return "\n".join(out)


HF_REPO, HF_DIR = "zahir9897/smartvet-sg-results", "nb15_vqa_pilot_v1"
PHOTOS = ROOT / "_local" / "outputs" / "vqa_gen" / "pilot"
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2, 10), "claude-opus-5-5": (4, 20)}  # $ per 1M tokens in / out, table of 2026-11-03


def _hf():
    import os
    from dotenv import load_dotenv
    from huggingface_hub import HfApi
    load_dotenv(ROOT / ".env")
    return HfApi(token=os.environ["HF_TOKEN"])


def upload():
    _hf().upload_file(path_or_fileobj=prompt(show=False).encode("utf-8"), path_in_repo=f"{HF_DIR}/input/prompt.txt",
                      repo_id=HF_REPO, repo_type="model", commit_message="nb15 input: prompt")
    print("prompt uploaded")


def pull():
    from huggingface_hub import hf_hub_download
    api = _hf()
    for n in ("qwen_answers.csv", "summary.json"):
        p = hf_hub_download(HF_REPO, f"{HF_DIR}/{n}", repo_type="model", token=api.token, force_download=True)
        (OUT / n.replace("summary", "qwen_summary")).write_bytes(Path(p).read_bytes())
    print(pd.read_csv(OUT / "qwen_answers.csv").shape, "->", OUT)


def claude():
    import base64, os, time
    model = sys.argv[sys.argv.index("--model") + 1]
    if "--paid" not in sys.argv:
        sys.exit("This run costs money. Add --paid after the student has approved it.")
    import anthropic
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    client = anthropic.Anthropic()
    text = prompt(show=False)
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    side = int(sys.argv[sys.argv.index("--min-side") + 1]) if "--min-side" in sys.argv else 0
    f = OUT / (f"{model}_answers.csv" if not (only or side) else f"{model}_min{side}_rerun.csv")   # a rerun never mixes with the pilot file
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    done = {r["pilot_id"] for r in rows}
    for p in sorted(PHOTOS.glob("p*.jpg")):
        if p.stem in done or (only and p.stem not in only):
            continue
        t0, data = time.time(), p.read_bytes()
        if side:                                         # small photos are sent enlarged (short side = side)
            import io
            from PIL import Image
            im = Image.open(p).convert("RGB")
            if min(im.size) < side:
                k = side / min(im.size)
                im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
                b = io.BytesIO(); im.save(b, "JPEG", quality=95); data = b.getvalue()
        m = client.messages.create(model=model, max_tokens=4000, messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.standard_b64encode(data).decode()}},
            {"type": "text", "text": text}]}])
        raw = "".join(b.text for b in m.content if b.type == "text")
        rows.append({"pilot_id": p.stem, "stop": m.stop_reason, "in_tokens": m.usage.input_tokens,
                     "out_tokens": m.usage.output_tokens, "seconds": round(time.time() - t0, 1), "raw": raw})
        pd.DataFrame(rows).to_csv(f, index=False)          # saved after every photo
        print(p.stem, m.stop_reason, m.usage.input_tokens, m.usage.output_tokens, flush=True)
    d = pd.DataFrame(rows)
    pi, po = PRICE.get(model, (float("nan"),) * 2)
    cost = (d.in_tokens.sum() * pi + d.out_tokens.sum() * po) / 1e6
    print(f"{len(d)} photos | tokens in {d.in_tokens.sum()} out {d.out_tokens.sum()} | "
          f"${cost:.3f} at the table price ({pi}/{po}), ${cost / len(d):.4f} per photo")


def _parse(raw):
    raw = str(raw)
    try:
        return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except ValueError:
        return None


PLAIN = {"mouth_vesicles": "blisters in the mouth", "mouth_erosions": "wounds / raw red areas in the mouth",
         "drooling": "saliva hanging from the mouth", "nasal_discharge": "fluid from the nose",
         "skin_nodules": "lumps on the skin", "skin_crusts_scabs": "crusts or scabs on the skin",
         "skin_ulcer_necrosis": "open wounds on the skin", "hair_loss": "patches without hair",
         "hoof_lesions": "wounds on the foot / hoof", "lameness_posture": "standing as if a leg hurts",
         "eye_discharge": "fluid from the eye", "swollen_lymph_nodes": "swelling under the skin (lymph node)"}


def _items():
    """One row per photo and model, in a fixed random order (photos mixed, models mixed inside a photo)."""
    rows, bad = [], {}
    for f in sorted(OUT.glob("*_answers.csv")):
        if f.name.startswith("review"):
            continue
        for r in pd.read_csv(f, dtype=str, keep_default_na=False).itertuples():
            a = _parse(r.raw)
            if a is None:
                continue
            signs, reg, ctx = a.get("signs") or {}, a.get("regions") or {}, a.get("context") or {}
            signs = {k: v for k, v in signs.items() if k in PLAIN}
            if not signs and not reg:                    # wrong form (no sign answered): cannot be judged, counted apart
                bad[f.name[:-12]] = bad.get(f.name[:-12], 0) + 1
                continue
            yes = [k for k, v in signs.items() if str(v).lower() in ("yes", "true")]
            seen = [k.replace("_", " ") for k, v in reg.items() if str(v).lower() == "yes"]
            t = "<b>The AI is sure about: " + ("no problem</b>" if not yes else "</b><ul>" + "".join(
                f"<li><b>{PLAIN.get(k, k)}</b>" + (f" ({(a.get('where') or {}).get(k)})" if (a.get("where") or {}).get(k) else "")
                + "</li>" for k in yes) + "</ul>")
            t += ("<br>" if not yes else "") + "Parts of the animal it could see: " + (", ".join(seen) or "none")
            ct = [PLAIN.get(k, k) for k, v in signs.items() if str(v).lower() == "cannot tell"]
            if ct:
                t += "<br><b>It could not tell about:</b> " + ", ".join(ct)
            if str(ctx.get("other_abnormal", "")).strip().lower() not in ("", "none", "no", "nothing"):
                t += "<br>Its extra note: " + str(ctx["other_abnormal"])
            rows.append({"model": f.name[:-12], "pilot_id": r.pilot_id, "said_yes": " ".join(yes), "text": t})
    d = pd.DataFrame(rows)
    print("answers in a wrong form, left out:", bad)
    rng = np.random.default_rng(SEED)
    ph = {p: i for i, p in enumerate(rng.permutation(sorted(d.pilot_id.unique())))}
    d["o1"], d["o2"] = d.pilot_id.map(ph), rng.random(len(d))
    d = d.sort_values(["o1", "o2"], kind="stable").reset_index(drop=True)
    d["item"] = [f"v{i:03d}" for i in range(len(d))]
    return d


PAGE = """<!doctype html><meta charset=utf-8><title>VQA answer check</title>
<style>body{font:18px sans-serif;margin:12px;background:#f4f1ea;color:#222}#im{height:58vh;max-width:96vw;object-fit:contain;
background:#ddd}#t{background:#fff;border:1px solid #999;padding:8px 12px;margin:8px 0;max-width:900px}ul{margin:4px 0}
#k{font-size:20px}kbd{background:#333;color:#fff;padding:2px 9px;border-radius:4px}button{font-size:16px;padding:6px 12px}</style>
<div id=n></div><img id=im><div id=t></div><div id=k></div>
<p><button onclick=save()>Download answers</button> <kbd>Backspace</kbd> go back</p>
<script>const IT=__ITEMS__,IMG=__IMG__,KEY='vqa_review___TAG__';
const Q1='<b>Look at the photo. Is the AI right?</b><br><kbd>Y</kbd> yes &nbsp; <kbd>N</kbd> no &nbsp; <kbd>U</kbd> I cannot tell',
Q2='<b>What is wrong?</b><br><kbd>1</kbd> it says a problem that is not there &nbsp; <kbd>2</kbd> it missed a problem I can see &nbsp; <kbd>3</kbd> both';
let A=JSON.parse(localStorage.getItem(KEY)||'{}'),i=0,why=false;while(i<IT.length-1&&A[IT[i].item])i++;
function show(){const x=IT[i];document.getElementById('im').src='data:image/jpeg;base64,'+IMG[x.p];
document.getElementById('t').innerHTML=x.text;
document.getElementById('k').innerHTML=(why?Q2:Q1)+(A[x.item]&&!why?'<br>(your answer: '+A[x.item]+')':'');
document.getElementById('n').textContent='Photo '+(i+1)+' of '+IT.length}
function put(v){A[IT[i].item]=v;localStorage.setItem(KEY,JSON.stringify(A));why=false;if(i+1<IT.length)i++;show()}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();
if(k=='backspace'){if(why)why=false;else if(i)i--;show();return}
if(why){const v={1:'wrong_extra',2:'wrong_missed',3:'wrong_both'}[k];if(v)put(v);return}
if(k=='y')put('right');else if(k=='u')put('cannot_tell');else if(k=='n'){why=true;show()}});
function save(){const t='item,answer\\n'+IT.filter(x=>A[x.item]).map(x=>x.item+','+A[x.item]).join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='vqa_review_answers.csv';a.click()}
show()</script>"""


def review():
    import base64, hashlib
    d = _items()
    img = {p: base64.b64encode((PHOTOS / f"{p}.jpg").read_bytes()).decode() for p in sorted(d.pilot_id.unique())}
    it = [{"item": r.item, "p": r.pilot_id, "text": r.text} for r in d.itertuples()]
    tag = hashlib.md5(json.dumps(it).encode()).hexdigest()[:8]
    out = PHOTOS.parent / "review.html"
    out.write_text(PAGE.replace("__ITEMS__", json.dumps(it)).replace("__IMG__", json.dumps(img)).replace("__TAG__", tag),
                   encoding="utf-8")
    d[["item", "model", "pilot_id", "said_yes"]].to_csv(PHOTOS.parent / "review_key.csv", index=False)
    print(len(d), "photo answers:", d.groupby("model").size().to_dict(), "->", out)


def score():
    a = pd.read_csv(sys.argv[sys.argv.index("--answers") + 1], dtype=str)
    k = pd.read_csv(PHOTOS.parent / "review_key.csv", dtype=str, keep_default_na=False)
    d = k.merge(a, on="item", how="left").merge(pd.read_csv(OUT / "pilot_photos.csv", dtype=str)[["pilot_id", "label", "source"]])
    d.to_csv(OUT / "review_answers.csv", index=False)
    res = {"note": "judged by the student by eye, blind to class and model; not a vet check", "models": {}}
    for m, g in d.groupby("model"):
        res["models"][m] = {"photos": len(g), "judged": int(g.answer.notna().sum()),
                            "answers": g.answer.value_counts().to_dict(),
                            "answers_by_class": {c: x.answer.value_counts().to_dict() for c, x in g.groupby("label")},
                            "answers_when_ai_found_a_problem": g[g.said_yes != ""].answer.value_counts().to_dict()}
    (OUT / "review_score.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"pilot": pilot, "prompt": prompt, "upload": upload, "pull": pull, "claude": claude,
     "review": review, "score": score}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
