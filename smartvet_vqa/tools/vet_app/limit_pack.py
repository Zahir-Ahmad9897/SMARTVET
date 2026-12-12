"""Limit the vet page to a list of photos (for example the 1,591 photos left after removing copies).

Reads the live manifest.json from the private HF repo, keeps only the items whose id is in the given lists,
and writes a new manifest (version + 1) to <out>/upload/manifest.json. The old manifest is saved in <out>/private/.
Item numbers "n" do not change, so answers already saved (stored by n and id) stay valid.
Photos are not deleted from HF; the page only shows what the manifest lists.

  python tools/vet_app/limit_pack.py --repo zahir9897/smartvet-vet-review \
      --keep results/vqa_clean_v1/keep.csv results/vqa_clean_v1/vet_check.csv --out _local/outputs/vet_app_pack_clean
Then upload only the manifest (ask the owner first; the vet sees the change on the next open):
  hf upload zahir9897/smartvet-vet-review _local/outputs/vet_app_pack_clean/upload/manifest.json manifest.json --repo-type dataset
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def limit(man, ids):
    items = [it for it in man["items"] if it["id"] in ids]
    return {**man, "version": man.get("version", 0) + 1, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "limited_to": len(items), "items": items}


def batches(items, size=500, shared=60, pool=224):
    """Same rule as pickBatch() in index.html: number of photos per batch."""
    p = [x for x in items if x["n"] < pool]
    k = min(shared, len(p), size)
    sh = {p[i * len(p) // k]["id"] for i in range(k)} if k else set()
    own = [x for x in items if x["id"] not in sh]
    step = size - k
    return [k + len(own[i:i + step]) for i in range(0, len(own), step)], len(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--keep", nargs="+", required=True, help="CSV files with a column id")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download
    load_dotenv(ROOT / ".env")
    src = hf_hub_download(a.repo, "manifest.json", repo_type="dataset", token=os.environ.get("HF_TOKEN"), force_download=True)
    man = json.loads(Path(src).read_text(encoding="utf-8"))
    ids = set()
    for f in a.keep:
        ids |= set(pd.read_csv(f)["id"].astype(str))
    new = limit(man, ids)
    out = Path(a.out)
    (out / "upload").mkdir(parents=True, exist_ok=True)
    (out / "private").mkdir(exist_ok=True)
    (out / "private" / f"manifest_v{man.get('version', 0)}_before.json").write_text(json.dumps(man, separators=(",", ":")), encoding="utf-8")
    (out / "upload" / "manifest.json").write_text(json.dumps(new, separators=(",", ":")), encoding="utf-8")
    cfg = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf-8")).get("batch", {})
    sizes, pool = batches(new["items"], cfg.get("size", 500), cfg.get("shared", 60), cfg.get("shared_pool", 224))
    missing = ids - {it["id"] for it in man["items"]}
    print(f"manifest v{man.get('version')} -> v{new['version']}: {len(man['items'])} -> {len(new['items'])} photos "
          f"({len(missing)} listed ids not in the manifest)")
    print(f"shared pool (n < {cfg.get('shared_pool', 224)}): {pool} photos; batch sizes b=1..{len(sizes)}: {sizes}")
    print("written:", out / "upload" / "manifest.json")


if __name__ == "__main__":
    main()
