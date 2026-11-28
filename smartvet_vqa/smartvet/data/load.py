"""Load the internal dataset from the Hugging Face repo into a per-image table.

Output columns: id, path, split_orig, disease, region, image_quality, visible_findings, source.
Images are written once to WORK/images/<id>.jpg.  No deep-learning import here.
"""
import io, os
from pathlib import Path
import pandas as pd
from PIL import Image
from ..config import WORK, HF_DATA_REPO

def _to_pil(v):
    if isinstance(v, Image.Image):
        return v
    if isinstance(v, dict):
        if v.get("bytes"):
            return Image.open(io.BytesIO(v["bytes"]))
        if v.get("path") and os.path.exists(v["path"]):
            return Image.open(v["path"])
    if isinstance(v, (bytes, bytearray)):
        return Image.open(io.BytesIO(v))
    raise ValueError("unknown image cell type: %r" % type(v))

def load_internal(repo: str = HF_DATA_REPO, token: str | None = None) -> pd.DataFrame:
    """One row per unique image (the VQA rows are collapsed by image id)."""
    from huggingface_hub import snapshot_download
    local = snapshot_download(repo, repo_type="dataset", token=token or os.environ.get("HF_TOKEN"))
    parts = []
    for pq in sorted(Path(local).rglob("*.parquet")):
        df = pd.read_parquet(pq)
        if "split" not in df.columns:
            df["split"] = pq.stem.split("-")[0].replace("validation", "val")
        parts.append(df)
    if not parts:
        raise FileNotFoundError(f"no parquet files in {repo}")
    df = pd.concat(parts, ignore_index=True)
    id_col = next(c for c in ["image_id", "id", "img_id"] if c in df.columns)
    img_col = next(c for c in ["image", "img", "image_bytes"] if c in df.columns)
    lab_col = next(c for c in ["disease", "label", "class"] if c in df.columns)
    keep = df.drop_duplicates(id_col).reset_index(drop=True)
    out_dir = WORK / "images" / "internal"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    from tqdm.auto import tqdm
    for _, r in tqdm(keep.iterrows(), total=len(keep), desc="saving internal images"):
        p = out_dir / f"{r[id_col]}.jpg"
        if not p.exists():
            _to_pil(r[img_col]).convert("RGB").save(p, quality=95)
        rows.append({
            "id": str(r[id_col]), "path": str(p), "split_orig": r["split"],
            "disease": r[lab_col], "region": r.get("region", "unknown"),
            "image_quality": r.get("image_quality", "unknown"),
            "visible_findings": r.get("visible_findings", ""), "source": "internal",
        })
    return pd.DataFrame(rows)
