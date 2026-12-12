"""AI suggestions for the photos that have no model suggestion yet (validation and training photos), for build_pack.py.

  python tools/vet_app/ai_from_dataset.py --split val --out _local/outputs/vet_app_pack
  python tools/vet_app/ai_from_dataset.py --split train --out _local/outputs/vet_app_pack

Reads results/split_v2.csv (one row per photo) and configs/cattle/signs.json (keywords per sign), downloads the dataset
parquet files from Hugging Face (HF_TOKEN in the environment or in .env) and writes
  <out>/src_images/<id>.jpg           the photos of that split
  <out>/ai_answers_<split>.csv        the --ai file for build_pack.py

Where the suggestion comes from (weaker than a model prediction, say so in any report):
  diagnosis = the dataset label of the photo (folder label, UNVERIFIED);
  body part = the 'view' column;
  signs     = keyword match on the teacher's text for that photo ('present' if a keyword is found in a phrase that is
              not a negation such as "no visible nodules", else 'absent'),
              only for the signs of the suggested body part;
  quality   = left open, the vet taps it.
"""
import argparse, csv, io, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEG = re.compile(r"\b(no|not|without|absence|absent|free of)\b")
VIEW = {"mouth/head": ["mouth"], "foot/leg": ["feet"], "body/skin": ["skin"]}      # other views: no body part suggested

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["val", "train", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default="zahir9897/cattle-lsd-fmd-vqa")
    ap.add_argument("--no-images", action="store_true", help="only write the CSV")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "tools/vet_app/config.json").read_text(encoding="utf-8"))
    pack = json.loads((ROOT / "configs/cattle/signs.json").read_text(encoding="utf-8"))["signs"]
    reg_signs = {r["id"]: r["signs"] for r in cfg["regions"]}; signs = list(cfg["signs"])
    with open(ROOT / "results/split_v2.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == a.split]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows_out = []
    for r in rows:
        regions = VIEW.get(r["view"], [])
        # the teacher text is a list of short phrases; a phrase like "no visible nodules" must not count as a sign
        ps = [x.strip() for pair in re.findall(r"'([^']*)'|\"([^\"]*)\"", r["visible_findings"].lower()) for x in pair if x.strip()] or [r["visible_findings"].lower()]
        text = " | ".join(x for x in ps if not NEG.search(x))
        row = {"image": r["id"] + ".jpg", "ai_diagnosis": r["disease"], "ai_regions": "|".join(regions), "ai_quality": ""}
        for s in signs:
            asked = any(s in reg_signs[g] for g in regions)
            row["ai_" + s] = ("present" if any(k in text for k in pack[s]["keywords"]) else "absent") if asked and s in pack else ""
        rows_out.append(row)
    p = out / f"ai_answers_{a.split}.csv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
    pres = sum(v == "present" for r in rows_out for k, v in r.items() if k.startswith("ai_") and k not in ("ai_diagnosis", "ai_regions", "ai_quality"))
    print(f"{a.split}: {len(rows_out)} photos -> {p}; no body part suggested for {sum(not r['ai_regions'] for r in rows_out)}; signs suggested present: {pres}")
    if a.no_images: return
    tok = os.environ.get("HF_TOKEN")
    if not tok and (ROOT / ".env").exists():
        m = re.search(r"HF_TOKEN\s*=\s*['\"]?([^'\"\s]+)", (ROOT / ".env").read_text(encoding="utf-8")); tok = m.group(1) if m else None
    import pandas as pd
    from huggingface_hub import hf_hub_download
    name = {"val": "validation", "train": "train", "test": "test"}[a.split]
    pq = hf_hub_download(a.repo, f"data/{name}-00000-of-00001.parquet", repo_type="dataset", token=tok)
    cols = pd.read_parquet(pq, columns=None).columns
    id_col = next(c for c in ["image_id", "id", "img_id"] if c in cols); img_col = next(c for c in ["image", "img", "image_bytes"] if c in cols)
    df = pd.read_parquet(pq, columns=[id_col, img_col]).drop_duplicates(id_col)
    want = {r["id"] for r in rows}; img_dir = out / "src_images"; img_dir.mkdir(exist_ok=True); n = 0
    for i, v in zip(df[id_col].astype(str), df[img_col]):
        if i not in want: continue
        b = v["bytes"] if isinstance(v, dict) else v
        (img_dir / f"{i}.jpg").write_bytes(bytes(b)); n += 1
    print(f"{a.split}: {n} of {len(want)} photos written to {img_dir}")
    if n < len(want): sys.exit("some photos are missing in the parquet file")

if __name__ == "__main__":
    main()
