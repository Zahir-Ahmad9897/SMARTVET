"""Image cache for notebook 08: every image once as uint8 (N, size, size, 3) in one .npy file.

Training jobs read this file (memory-mapped) and augment on the GPU, so image decoding is paid once.
Short side is resized to `size`, then the centre square is kept.
"""
import numpy as np
from PIL import Image

def load_square(path, size=256):
    im = Image.open(path)
    try: im.draft("RGB", (size * 2, size * 2))                 # faster JPEG decoding; no effect on other formats
    except Exception: pass
    im = im.convert("RGB"); w, h = im.size; s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR); w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), np.uint8)

def build_cache(paths, out, size=256, extra=0, workers=4):
    """Writes the images to `out` (.npy). `extra` empty rows are added at the end (for planted copies).
    Returns the writable memmap."""
    from concurrent.futures import ThreadPoolExecutor
    from tqdm.auto import tqdm
    paths = list(paths)
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(paths) + extra, size, size, 3))
    def one(i): arr[i] = load_square(paths[i], size)
    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(one, range(len(paths))), total=len(paths), desc="image cache"))
    arr.flush()
    return arr
