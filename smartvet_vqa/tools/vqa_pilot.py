"""Blind check of the Qwen VQA answers on a small sample of test photos.

make  : download the test split of the HF dataset, draw N photos (same number per class, fixed seed),
        save them under neutral names, and write blind.json (photo id + image QA only, no label, no file name)
        and key.json (photo id -> real id, class, region). The judge must never see key.json.
score : read the judge files verdicts_*.json, join them with key.json, print and save the counts.

Verdicts: supported | contradicted | not_visible | needs_label
Usage:
  python tools/vqa_pilot.py make --n 50
  python tools/vqa_pilot.py score
"""
import argparse
import collections
import csv
import glob
import io
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "_local", "outputs", "vqa_pilot")
OUT = os.path.join(ROOT, "results", "vqa_pilot_v1")
REPO = "zahir9897/cattle-lsd-fmd-vqa"
VERDICTS = ["supported", "contradicted", "not_visible", "needs_label"]


def make(n, seed):
    import pandas as pd
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download
    from PIL import Image

    load_dotenv(os.path.join(ROOT, ".env"))
    path = hf_hub_download(REPO, "data/test-00000-of-00001.parquet", repo_type="dataset",
                           token=os.environ.get("HF_TOKEN"))
    df = pd.read_parquet(path)
    rng = random.Random(seed)
    classes = sorted(df["disease"].unique())
    picked = []
    for i, c in enumerate(classes):
        idx = list(df.index[df["disease"] == c])
        rng.shuffle(idx)
        k = n // len(classes) + (1 if i < n % len(classes) else 0)
        picked += idx[:k]
    rng.shuffle(picked)

    os.makedirs(os.path.join(WORK, "images"), exist_ok=True)
    blind, key = [], {}
    for j, ix in enumerate(picked, 1):
        row = df.loc[ix]
        pid = f"p{j:03d}"
        im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        im.thumbnail((1024, 1024))
        im.save(os.path.join(WORK, "images", pid + ".jpg"), quality=90)
        qa = [{"qid": f"{pid}_q{t:02d}", "type": q["type"], "question": q["question"], "answer": q["answer"]}
              for t, q in enumerate(row["qa"], 1) if q["kind"] == "image"]
        blind.append({"pid": pid, "qa": qa})
        key[pid] = {"id": row["id"], "disease": row["disease"], "region": row["region"]}
    json.dump(blind, open(os.path.join(WORK, "blind.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(key, open(os.path.join(WORK, "key.json"), "w", encoding="utf-8"), indent=1)
    print("photos:", len(blind), "| image QA:", sum(len(b["qa"]) for b in blind), "| folder:", WORK)


def score():
    blind = json.load(open(os.path.join(WORK, "blind.json"), encoding="utf-8"))
    key = json.load(open(os.path.join(WORK, "key.json"), encoding="utf-8"))
    qa = {q["qid"]: q for b in blind for q in b["qa"]}
    got = {}
    for f in sorted(glob.glob(os.path.join(WORK, "verdicts_*.json"))):
        for v in json.load(open(f, encoding="utf-8")):
            got[v["qid"]] = v
    missing = [q for q in qa if q not in got]
    bad = [q for q, v in got.items() if q not in qa or v.get("verdict") not in VERDICTS]
    total = collections.Counter()
    by_type = collections.defaultdict(collections.Counter)
    by_class = collections.defaultdict(collections.Counter)
    rows = []
    for qid, q in qa.items():
        if qid not in got or qid in bad:
            continue
        v = got[qid]
        k = key[qid.split("_")[0]]
        total[v["verdict"]] += 1
        by_type[q["type"]][v["verdict"]] += 1
        by_class[k["disease"]][v["verdict"]] += 1
        rows.append([qid, k["id"], k["disease"], q["type"], q["question"], q["answer"], v["verdict"], v.get("reason", "")])
    n = sum(total.values())
    summary = {"photos": len(blind), "image_qa": len(qa), "judged": n, "missing": len(missing), "bad_rows": len(bad),
               "total": dict(total), "share": {k: round(total[k] / n, 3) for k in VERDICTS} if n else {},
               "by_type": {k: dict(v) for k, v in sorted(by_type.items())},
               "by_class": {k: dict(v) for k, v in sorted(by_class.items())},
               "note": "Judge = Claude, blind to class and file name. Model judgement, not a vet check."}
    os.makedirs(OUT, exist_ok=True)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), indent=1)
    with open(os.path.join(OUT, "verdicts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "image_id", "disease", "type", "question", "answer", "verdict", "reason"])
        w.writerows(rows)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    make(a.n, a.seed) if a.cmd == "make" else score()
