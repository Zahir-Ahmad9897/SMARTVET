"""Paths and constants. Works on Kaggle (/kaggle/working) and locally."""
import json, os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("SMARTVET_WORK", "/kaggle/working" if Path("/kaggle").exists() else PKG_ROOT / "_local" / "outputs"))
HF_DATA_REPO = os.environ.get("SMARTVET_HF_DATA", "zahir9897/cattle-lsd-fmd-vqa")
SEED = 42
CLASSES = ["FMD", "Healthy", "LSD"]

def load_pack(species: str = "cattle") -> dict:
    with open(PKG_ROOT / "configs" / species / "signs.json", encoding="utf-8") as f:
        return json.load(f)
