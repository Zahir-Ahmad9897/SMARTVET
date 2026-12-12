"""Pack the photos kept by tools/cross_check.py (keep = True in results/cross_check_v1/photos.csv) for the Kaggle
embedding check (notebook 09). Photos are resized (long side 336 px; the embedding shrinks every photo to 320 px or less) and renamed x00000.jpg.

  python tools/cross_check_pack.py --src cows_fmd="<folder>" --src lumpy_unbal="<folder>" ...   (same --src as cross_check.py)
Output: _local/outputs/cross_check_pack/pack.zip and manifest.csv (id, source, class, rel). A source added later (as the last
--src of cross_check.py, so earlier ids do not change) is packed alone: --from-id <first new number> --name pack2. Upload both to the private
HF dataset repo read by notebook 09.
"""
import argparse, os, zipfile, io
import pandas as pd
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "_local", "outputs", "cross_check_pack")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--from-id", type=int, default=0, help="pack only photos from this number on (sources added later)")
    ap.add_argument("--to-id", type=int, default=None, help="stop before this number")
    ap.add_argument("--name", default="pack", help="pack -> pack.zip + manifest.csv; pack2 -> pack2.zip + manifest2.csv")
    ap.add_argument("--px", type=int, default=336, help="long side in pixels (the embedding looks at 320 px or less, so 336 loses nothing)")
    a = ap.parse_args()
    src = dict(s.split("=", 1) for s in a.src)
    T = pd.read_csv(os.path.join(ROOT, "results", "cross_check_v1", "photos.csv"), keep_default_na=False)
    T = T[T["keep"].astype(str) == "True"].reset_index(drop=True)
    T.insert(0, "id", [f"x{n:05d}" for n in range(len(T))])
    T = T.iloc[a.from_id:a.to_id]
    man = "manifest" + a.name[4:] + ".csv"
    os.makedirs(OUT, exist_ok=True)
    with zipfile.ZipFile(os.path.join(OUT, a.name + ".zip"), "w", zipfile.ZIP_STORED) as z:
        for pid, s, rel in zip(T["id"], T["source"], T["rel"]):
            im = ImageOps.exif_transpose(Image.open(os.path.join(src[s], rel))).convert("RGB"); im.thumbnail((a.px, a.px), Image.LANCZOS)
            b = io.BytesIO(); im.save(b, "JPEG", quality=78, optimize=True); z.writestr(f"img/{pid}.jpg", b.getvalue())
    T[["id", "source", "class", "rel"]].to_csv(os.path.join(OUT, man), index=False)
    print(len(T), "photos |", round(os.path.getsize(os.path.join(OUT, a.name + ".zip")) / 2**20), "MB |", T.groupby(["source", "class"]).size().to_dict())

if __name__ == "__main__":
    main()
