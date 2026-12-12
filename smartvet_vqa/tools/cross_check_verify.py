"""Second look at the final photo list (clean project photos + kept new photos) with the notebook 09 embeddings.

Reads images.csv and emb_upright.npy of notebook 09 from HF and compares every kept photo with every other kept photo
(upright DINOv2 similarity only; the notebook rule also tries 12 rotations and the mirror). It answers two questions:
is any pair at or above the copy threshold still inside the list (should be none), and which pairs sit just below it
(these are the ones to look at by hand).

  python tools/cross_check_verify.py [--thr 0.93] [--low 0.90]
Output: results/cross_check_v1/verify_summary.json, verify_borderline.csv (pairs with low <= similarity < thr)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "cross_check_v1")
HF_OUT, HF_DIR = "zahir9897/smartvet-sg-results", "nb09_cross_check_v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.93)
    ap.add_argument("--low", type=float, default=0.90)
    a = ap.parse_args()
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download
    load_dotenv(os.path.join(ROOT, ".env"))
    get = lambda f: hf_hub_download(HF_OUT, f"{HF_DIR}/{f}", repo_type="model", token=os.environ.get("HF_TOKEN"), force_download=True)
    T = pd.read_csv(get("images.csv"), keep_default_na=False)
    E = np.load(get("emb_upright.npy")).astype(np.float32)
    assert len(T) == len(E), "images.csv and emb_upright.npy do not have the same rows"
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    clean = pd.read_csv(os.path.join(ROOT, "results", "vqa_clean_v1", "keep.csv"))
    new = pd.read_csv(os.path.join(OUT, "final_keep.csv"), keep_default_na=False)
    lab = dict(zip(clean["id"], clean["disease"])) | dict(zip(new["id"], new["label"]))
    idx = np.where(T["id"].isin(lab).values)[0]
    ids, src = T["id"].values[idx], T["source"].values[idx]
    S = E[idx] @ E[idx].T
    iu = np.triu_indices(len(idx), 1)
    s = S[iu]
    hi = s >= a.thr
    band = (s >= a.low) & ~hi
    B = pd.DataFrame({"a": ids[iu[0][band]], "b": ids[iu[1][band]], "sim": s[band].round(4),
                      "source_a": src[iu[0][band]], "source_b": src[iu[1][band]]})
    B["label_a"], B["label_b"] = B["a"].map(lab), B["b"].map(lab)
    B = B.sort_values("sim", ascending=False)
    B.to_csv(os.path.join(OUT, "verify_borderline.csv"), index=False)
    kind = np.where((B.source_a == "internal") & (B.source_b == "internal"), "project-project",
                    np.where((B.source_a == "internal") | (B.source_b == "internal"), "project-new", "new-new"))
    out = {"photos_in_final_list": int(len(idx)), "project_clean": int((src == "internal").sum()), "new_kept": int((src != "internal").sum()),
           "missing_from_notebook_table": int(len(lab) - len(idx)),
           "similarity": "upright DINOv2-B only (the notebook rule also uses rotations, mirror and image hashes)",
           f"pairs_at_or_above_{a.thr}": int(hi.sum()),
           f"pairs_{a.low}_to_{a.thr}": int(band.sum()), "borderline_by_kind": pd.Series(kind).value_counts().to_dict(),
           "borderline_two_different_labels": int((B.label_a != B.label_b).sum()),
           "photos_in_a_borderline_pair": int(len(set(B.a) | set(B.b))),
           "highest_similarity_left": float(s.max().round(4))}
    json.dump(out, open(os.path.join(OUT, "verify_summary.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
