"""Copy the vet's answers from the private Hugging Face repo into CSV files on this computer.

  python tools/vet_app/pull_labels.py --repo <user>/<repo> [--out _local/outputs/vet_labels] [--traps _local/outputs/vet_app_pack/private/traps.csv]

Needs a Hugging Face login on this computer (hf auth login) or HF_TOKEN in the environment.
One CSV per rater: vet_app_<rater>.csv. Signs of a body part the vet did not mark as visible are written as "na"
(not assessable). Part 1 rows (mode blind) are gold labels. Part 2 rows (mode check) are vet-checked AI labels:
use them for training only, and never use a row where a planted wrong answer was confirmed (trap_caught = no).
Photos the vet skipped (action = skipped) have no labels: they stay in the CSV and are also listed in
vet_app_<rater>_unverified.csv. Column batch = the batch number of the link (0 = link without a batch).
"""
import argparse, csv, json, statistics, time
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", help="HF repo id, e.g. user/smartvet-vet-review")
    ap.add_argument("--repo-type", default="dataset")
    ap.add_argument("--local", help="read from this folder instead of Hugging Face (a copy of the repo)")
    ap.add_argument("--out", default="_local/outputs/vet_labels")
    ap.add_argument("--traps", help="private/traps.csv written by build_pack.py")
    a = ap.parse_args()
    if a.local: src = Path(a.local)
    else:
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(a.repo, repo_type=a.repo_type, allow_patterns=["answers/*", "answers/**", "config.json", "manifest.json"]))
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    items = {it["id"]: it for it in man["items"]}
    reg_signs = {r["id"]: r["signs"] for r in cfg["regions"]}; signs = list(cfg["signs"])
    traps = {}
    if a.traps and Path(a.traps).exists():
        with open(a.traps, encoding="utf-8-sig", newline="") as f: traps = {Path(r["image"]).stem: r for r in csv.DictReader(f)}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    raters = sorted(p for p in (src / "answers").glob("*") if p.is_dir()) if (src / "answers").exists() else []
    if not raters: print("no answers in the repo yet"); return
    for rd in raters:
        ans = {}
        for f in sorted(rd.glob("*.json")):
            for k, v in json.loads(f.read_text(encoding="utf-8")).items():
                if k not in ans or v.get("t", 0) > ans[k].get("t", 0): ans[k] = v
        rows = []
        for k, v in sorted(ans.items(), key=lambda kv: kv[1].get("n", 0)):
            it = items.get(k, {}); ai = it.get("ai", {}); usable = v.get("action") not in ("rejected", "skipped")
            unsure = v.get("diagnosis") == "unsure" and not cfg.get("signs_when_unsure")
            vis = set(v.get("regions", [])); asked = {s for g in vis for s in reg_signs.get(g, [])}
            row = {"image": k + ".jpg", "n": v.get("n"), "batch": v.get("b", 0), "mode": v.get("mode"), "action": v.get("action"), "reject_reason": v.get("reject", ""),
                   "vet_regions": "|".join(g for g in reg_signs if g in vis), "vet_diagnosis": v.get("diagnosis", ""), "vet_quality": v.get("quality", "")}
            for s in signs:
                row[s] = "" if (not usable or unsure) else v.get("signs", {}).get(s, "") if s in asked else "na"
            row.update({"flag": int(bool(v.get("flag"))), "seconds": v.get("sec", ""),
                        "saved_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(v.get("t", 0) / 1000)), "manifest_version": v.get("mv", ""),
                        "ai_diagnosis_shown": ai.get("diagnosis", ""), "trap": int(k in traps),
                        "trap_caught": "" if k not in traps or v.get("action") == "skipped" else "yes" if v.get("action") in ("edited", "rejected") else "no"})
            rows.append(row)
        p = out / f"vet_app_{rd.name}.csv"
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        secs = [r["seconds"] for r in rows if isinstance(r["seconds"], (int, float))]
        act = {}
        for r in rows: act[(r["mode"], r["action"])] = act.get((r["mode"], r["action"]), 0) + 1
        tr = [r for r in rows if r["trap"] and r["trap_caught"]]
        skip = [r for r in rows if r["action"] == "skipped"]
        with open(out / f"vet_app_{rd.name}_unverified.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image", "n", "batch"]); w.writeheader(); w.writerows({c: r[c] for c in ("image", "n", "batch")} for r in skip)
        print(f"{rd.name}: {len(rows) - len(skip)} of {len(items)} photos answered, {len(skip)} skipped (unverified) -> {p}")
        print("  " + ", ".join(f"{m} {x}: {c}" for (m, x), c in sorted(act.items())))
        if secs: print(f"  median seconds per photo: {statistics.median(secs):.0f}")
        if tr: print(f"  planted wrong AI answers caught: {sum(r['trap_caught'] == 'yes' for r in tr)} of {len(tr)}")

if __name__ == "__main__":
    main()
