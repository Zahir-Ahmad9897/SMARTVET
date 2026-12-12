"""Build the folder that is uploaded to the private Hugging Face repo read by the vet page (tools/vet_app/index.html).

Part 1 (blind, no AI shown):
  python tools/vet_app/build_pack.py blind --sheet _local/vet_pack/vet_sheet.csv --images _local/vet_pack/images \
      --order-by _local/vet_pack/ai_suggestions.csv --out _local/outputs/vet_app_pack

Part 2 (AI answer shown, vet confirms or fixes) is added later to the SAME --out folder:
  python tools/vet_app/build_pack.py check --ai <ai_answers.csv> --images <folder> --out _local/outputs/vet_app_pack

ai_answers.csv columns: image, ai_diagnosis (FMD/LSD/Healthy/other), ai_regions (ids joined by |, e.g. mouth|feet),
ai_quality (good/fair/poor), and ai_<sign> = present / absent for every sign of the listed regions.

Output:  <out>/upload/   config.json, manifest.json, img/*.jpg  -> upload this folder to the HF repo
         <out>/private/  traps.csv (which AI answers were made wrong on purpose) -> NEVER upload
Photos are resized (long side 1024 px), EXIF removed. The order is fixed (seed 42) and balanced, so a vet who stops early
still leaves a usable set. Items are only ever appended: "n" numbers of earlier items never change (answers are stored by n).
"""
import argparse, csv, json, random, shutil, sys, time
from pathlib import Path
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
CLASSES = ["FMD", "LSD", "Healthy"]

def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))

def balanced_order(rows, key, seed=42):
    """Round-robin over the groups given by key(row); shuffled inside each group."""
    rng = random.Random(seed); groups = {}
    for r in rows: groups.setdefault(key(r), []).append(r)
    for g in groups.values(): rng.shuffle(g)
    names = sorted(groups); out = []
    while any(groups[n] for n in names):
        for n in names:
            if groups[n]: out.append(groups[n].pop())
    return out

def copy_image(src, dst, px=1024):
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    im.thumbnail((px, px), Image.LANCZOS)
    im.save(dst, "JPEG", quality=85, optimize=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["blind", "check"])
    ap.add_argument("--images", required=True, help="folder with the photos")
    ap.add_argument("--out", required=True, help="output folder (keep it outside git, e.g. _local/outputs/vet_app_pack)")
    ap.add_argument("--sheet", help="blind: CSV with a column 'image' (and optional 'model_region')")
    ap.add_argument("--order-by", help="blind: CSV with image, ai_diagnosis; used ONLY to balance the order, never shown")
    ap.add_argument("--ai", help="check: CSV with the AI answers to show")
    ap.add_argument("--trap-rate", type=float, default=0.05, help="check: share of AI answers given a wrong diagnosis on purpose")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    out = Path(a.out); up = out / "upload"; (up / "img").mkdir(parents=True, exist_ok=True); (out / "private").mkdir(exist_ok=True)
    man_p = up / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {"version": 0, "items": []}
    have = {it["id"] for it in man["items"]}
    images = Path(a.images); rng = random.Random(a.seed); new, traps, skipped = [], [], 0

    if a.mode == "blind":
        if not a.sheet: sys.exit("blind mode needs --sheet")
        rows = read_csv(a.sheet)
        group = {}
        if a.order_by: group = {r["image"]: r.get("ai_diagnosis", "") for r in read_csv(a.order_by)}
        rows = balanced_order(rows, lambda r: (group.get(r["image"], ""), r.get("model_region", "")), a.seed)
        for r in rows: new.append({"image": r["image"], "mode": "blind"})
    else:
        if not a.ai: sys.exit("check mode needs --ai")
        rows = balanced_order(read_csv(a.ai), lambda r: (r.get("ai_diagnosis", ""), r.get("ai_regions", "")), a.seed)
        reg_signs = {r["id"]: r["signs"] for r in cfg["regions"]}
        for r in rows:
            regions = [x for x in r.get("ai_regions", "").split("|") if x in reg_signs]
            signs = {}
            for g in regions:
                for s in reg_signs[g]:
                    v = r.get("ai_" + s, "").strip().lower()
                    if v in ("present", "absent"): signs[s] = v
            ai = {"diagnosis": r["ai_diagnosis"], "regions": regions, "quality": r.get("ai_quality", ""), "signs": signs}
            if ai["diagnosis"] in CLASSES and rng.random() < a.trap_rate:
                wrong = rng.choice([c for c in CLASSES if c != ai["diagnosis"]])
                traps.append({"image": r["image"], "ai_diagnosis_true": ai["diagnosis"], "ai_diagnosis_shown": wrong})
                ai["diagnosis"] = wrong
            new.append({"image": r["image"], "mode": "check", "ai": ai})

    n = max([it["n"] for it in man["items"]], default=-1) + 1
    for x in new:
        stem = Path(x["image"]).stem
        src = images / x["image"]
        if stem in have or not src.exists(): skipped += 1; continue
        copy_image(src, up / "img" / f"{stem}.jpg")
        it = {"n": n, "id": stem, "img": f"img/{stem}.jpg", "mode": x["mode"]}
        if "ai" in x: it["ai"] = x["ai"]
        man["items"].append(it); have.add(stem); n += 1
    kept = {it["id"] for it in man["items"]}
    traps = [t for t in traps if Path(t["image"]).stem in kept]

    man["version"] += 1; man["created"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man_p.write_text(json.dumps(man, separators=(",", ":")), encoding="utf-8")
    shutil.copy(HERE / "config.json", up / "config.json")
    if traps:
        tp = out / "private" / "traps.csv"; old = read_csv(tp) if tp.exists() else []
        with open(tp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image", "ai_diagnosis_true", "ai_diagnosis_shown"]); w.writeheader(); w.writerows(old + traps)
    mb = sum(p.stat().st_size for p in (up / "img").glob("*.jpg")) / 1e6
    counts = {m: sum(it["mode"] == m for it in man["items"]) for m in ("blind", "check")}
    print(f"manifest version {man['version']}: {counts['blind']} blind + {counts['check']} check photos, {mb:.1f} MB of photos")
    print(f"added now: {len(new) - skipped}, skipped (already there or file missing): {skipped}, traps added: {len(traps)}")
    print(f"upload the folder  {up}  to the private Hugging Face dataset repo, e.g.:")
    print(f'  hf upload <user>/<repo> "{up}" . --repo-type dataset')
    print(f"keep  {out / 'private'}  on this computer only")

if __name__ == "__main__":
    main()
