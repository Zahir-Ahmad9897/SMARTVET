"""Keep only the QA of the clean photo list (results/vqa_clean_v1/keep.csv) and give them the new split.

Reads the HF dataset zahir9897/cattle-lsd-fmd-vqa (parquet splits and extras/vqa_all.csv, extras/per_image.csv)
and writes a cleaned copy to _local/outputs/vqa_clean/dataset/ in the same layout:
  data/{train,validation,test}-00000-of-00001.parquet, extras/vqa_all.csv, extras/per_image.csv,
  extras/sharegpt_{train,val,test}.json, extras/stats.json, extras/knowledge_base.json (copied unchanged)
The QA text is NOT changed: it is still the Qwen output, with the errors found by the pilot (results/vqa_pilot_v1).
Nothing is uploaded.  Usage: python tools/vqa_subset.py
"""
import collections
import json
import os
import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "zahir9897/cattle-lsd-fmd-vqa"
KEEP = os.path.join(ROOT, "results", "vqa_clean_v1", "keep.csv")
OUT = os.path.join(ROOT, "_local", "outputs", "vqa_clean", "dataset")
PARTS = ["train", "validation", "test"]
SHORT = {"train": "train", "validation": "val", "test": "test"}


def get(path):
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download
    load_dotenv(os.path.join(ROOT, ".env"))
    return hf_hub_download(REPO, path, repo_type="dataset", token=os.environ.get("HF_TOKEN"))


def main():
    keep = pd.read_csv(KEEP).set_index("id")["split"]
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "extras"), exist_ok=True)

    df = pd.concat([pd.read_parquet(get(f"data/{p}-00000-of-00001.parquet")) for p in PARTS], ignore_index=True)
    n_in = len(df)
    df = df[df["id"].isin(keep.index)].copy()
    df["_split"] = df["id"].map(keep)
    for p in PARTS:
        part = df[df["_split"] == p].drop(columns="_split").sort_values("id").reset_index(drop=True)
        part.to_parquet(os.path.join(OUT, "data", f"{p}-00000-of-00001.parquet"), index=False)
        sg = [{"messages": list(map(dict, m)), "images": [f"images/{SHORT[p]}/{d}/{i}.jpg"]}
              for i, d, m in zip(part["id"], part["disease"], part["messages"])]
        json.dump(sg, open(os.path.join(OUT, "extras", f"sharegpt_{SHORT[p]}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    qa = pd.read_csv(get("extras/vqa_all.csv"))
    qa["id"] = qa["image_file"].str.extract(r"(img\d+)")[0]
    qa_in = len(qa)
    qa = qa[qa["id"].isin(keep.index)].copy()
    qa["split"] = qa["id"].map(keep).map(SHORT)
    qa["image_file"] = "images/" + qa["split"] + "/" + qa["disease"] + "/" + qa["id"] + ".jpg"
    qa.drop(columns="id").to_csv(os.path.join(OUT, "extras", "vqa_all.csv"), index=False)

    per = pd.read_csv(get("extras/per_image.csv"))
    per = per[per["id"].isin(keep.index)].copy()
    per["split"] = per["id"].map(keep).map(SHORT)
    per["image_file"] = "images/" + per["split"] + "/" + per["disease"] + "/" + per["id"] + ".jpg"
    per.to_csv(os.path.join(OUT, "extras", "per_image.csv"), index=False)
    shutil.copy(get("extras/knowledge_base.json"), os.path.join(OUT, "extras", "knowledge_base.json"))

    stats = {"images": int(df["id"].nunique()), "qa_pairs": len(qa), "images_before": n_in, "qa_pairs_before": qa_in,
             "qa_per_image_avg": round(len(qa) / max(df["id"].nunique(), 1), 1),
             "images_per_split": {SHORT[p]: int((df["_split"] == p).sum()) for p in PARTS},
             "qa_per_split": qa["split"].value_counts().to_dict(),
             "per_disease_images": df["disease"].value_counts().sort_index().to_dict(),
             "per_kind": qa["kind"].value_counts().to_dict(),
             "per_type": dict(sorted(collections.Counter(qa["type"]).items())),
             "clean_rule": "one photo per copy group (notebook 08, similarity >= 0.93); mixed-label groups left out; new split seed 42",
             "note": "QA text unchanged (Qwen3-VL-8B). Blind check of 50 test photos: 45% of image answers supported (results/vqa_pilot_v1)."}
    json.dump(stats, open(os.path.join(OUT, "extras", "stats.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
