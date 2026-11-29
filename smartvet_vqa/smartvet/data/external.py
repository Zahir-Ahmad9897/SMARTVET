"""External test sets (never used for training or threshold tuning).

Sources (as used by Valerio & Ticona 2026): Zenodo 7779246, Zenodo 11003967, Mendeley w36hpf86j2.
Class labels come from folder names, so they are UNVERIFIED and are reported that way.
If an automatic download fails, attach the files as a Kaggle dataset and pass its folder to `scan_folder`.
"""
import re, zipfile
from pathlib import Path
import pandas as pd
import requests
from ..config import WORK

ZENODO = ["7779246", "11003967"]
MENDELEY = "w36hpf86j2"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def _label_one(s: str):
    s = s.lower()
    if re.search(r"normal|healthy|health", s): return "Healthy"
    if re.search(r"lump|lsd", s): return "LSD"
    if re.search(r"fmd|foot.?and.?mouth|foot_mouth", s): return "FMD"
    return None

def label_from_path(p: str) -> str | None:
    """Label from the NEAREST folder first (e.g. 'Lumpy Skin Images Dataset/Normal Skin/x.jpg' -> Healthy)."""
    parts = re.split(r"[\\/]", p)[:-1]
    for part in reversed(parts):
        lab = _label_one(part)
        if lab: return lab
    return None if parts else _label_one(p)

def _get(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists(): return dest
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for c in r.iter_content(1 << 20): f.write(c)
    return dest

def _unzip_all(root: Path):
    for z in list(root.rglob("*.zip")):
        out = z.with_suffix("")
        if not out.exists():
            with zipfile.ZipFile(z) as zf: zf.extractall(out)

def download_zenodo(rec: str) -> Path:
    root = WORK / "external" / f"zenodo_{rec}"
    meta = requests.get(f"https://zenodo.org/api/records/{rec}", timeout=60).json()
    from tqdm.auto import tqdm
    for f in tqdm(meta.get("files", []), desc=f"zenodo {rec} download"):
        _get(f["links"]["self"], root / f["key"])
    _unzip_all(root)
    return root

def download_mendeley(ds: str = MENDELEY) -> Path:
    root = WORK / "external" / f"mendeley_{ds}"
    meta = requests.get(f"https://data.mendeley.com/public-api/datasets/{ds}", timeout=60).json()
    ver = meta.get("version")
    files = requests.get(f"https://data.mendeley.com/public-api/datasets/{ds}/files",
                         params={"folder_id": "root", "version": ver}, timeout=60).json()
    from tqdm.auto import tqdm
    for f in tqdm(files, desc="mendeley download"):
        url = f.get("content_details", {}).get("download_url")
        if url: _get(url, root / f["filename"])
    _unzip_all(root)
    return root

def scan_folder(root: Path, source: str) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(root).rglob("*")):          # sorted: same order on every machine -> same split
        if p.suffix.lower() in IMG_EXT:
            lab = label_from_path(str(p.relative_to(root)))
            if lab:
                rows.append({"id": f"{source}:{p.relative_to(root).as_posix()}", "path": str(p),
                             "disease": lab, "region": "unknown", "image_quality": "unknown",
                             "visible_findings": "", "source": source, "split": "external"})
    return pd.DataFrame(rows)

def load_external(extra_dirs: dict | None = None) -> pd.DataFrame:
    parts, log = [], []
    for rec in ZENODO:
        try: parts.append(scan_folder(download_zenodo(rec), f"zenodo_{rec}"))
        except Exception as e: log.append(f"zenodo {rec}: {e}")
    try: parts.append(scan_folder(download_mendeley(), f"mendeley_{MENDELEY}"))
    except Exception as e: log.append(f"mendeley: {e}")
    for name, d in (extra_dirs or {}).items():
        parts.append(scan_folder(Path(d), name))
    for l in log: print("[external] download failed ->", l, "| attach manually via extra_dirs")
    if parts:
        allp = pd.concat([p for p in parts if len(p)], ignore_index=True)
        from tqdm.auto import tqdm
        tqdm.pandas(desc="checking external images")
        ok = allp.path.progress_map(readable)
        print(f"[external] dropped {int((~ok).sum())} unreadable images")
        return allp[ok].reset_index(drop=True)
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

def readable(path) -> bool:
    """True if the image fully decodes (some public downloads contain truncated files)."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False
