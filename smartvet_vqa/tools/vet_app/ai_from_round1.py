"""Turn the round-1 AI suggestions (_local/vet_pack/ai_suggestions.csv) into the --ai file that build_pack.py reads.

  python tools/vet_app/ai_from_round1.py --ai _local/vet_pack/ai_suggestions.csv --out _local/outputs/vet_app_pack/ai_answers_round1.csv

A body part counts as "seen by the AI" when the AI gave present or absent for at least one of its signs.
Signs the AI marked "na" inside such a part, and the photo quality (the AI has none), are left open: the vet taps them.
"""
import argparse, csv, json
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ai", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.loads((Path(__file__).resolve().parent / "config.json").read_text(encoding="utf-8"))
    signs = list(cfg["signs"])
    with open(a.ai, encoding="utf-8-sig", newline="") as f: rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        val = {s: r.get("ai_" + s, "").strip().lower() for s in signs}
        regions = [g["id"] for g in cfg["regions"] if any(val[s] in ("present", "absent") for s in g["signs"])]
        row = {"image": r["image"], "ai_diagnosis": r["ai_diagnosis"], "ai_regions": "|".join(regions), "ai_quality": ""}
        row.update({"ai_" + s: val[s] if val[s] in ("present", "absent") else "" for s in signs})
        out.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"{len(out)} rows -> {a.out}; no body part suggested for {sum(not r['ai_regions'] for r in out)} photos")

if __name__ == "__main__":
    main()
