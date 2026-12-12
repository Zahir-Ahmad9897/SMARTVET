"""Marks and crops photos that carry a mark of how they were made: black corners (rotated picture) or a plain grey block.

Why: 144 of the 798 FMD photos left in the final list have black corners and almost no other photo has them, so a model
can learn "black corners = FMD" without looking at the animal (found 2026-12-11).

flags : every photo of the final list gets two numbers -> results/cross_check_v1/photo_flags.csv
        black_corners = how many of the 4 corner patches are almost all black (0 to 4)
        grey          = share of pixels with the padding grey (all channels within 3 of 128)
crop  : for photos with black_corners >= 3 or grey >= 0.2: find the content (all but the black or grey areas that touch
        the border) and its convex outline, turn the picture back upright (angle that makes the box around the outline
        smallest), cut the largest rectangle inside the outline both ways (straight, or turned upright) and keep the larger
        -> results/cross_check_v1/photo_fix.csv (action, angle, box in pixels of the turned photo, share of the content
        kept, the two numbers after the cut) and the fixed pictures in _local/outputs/photo_fix/img/
        A photo is left as it is (action "none: ...") when less than half of the content would stay. A night photo with a
        black background is also cut (the cut stays inside the lit part); column `solid` (content / outline) is low for them.
sheet : before / after pictures side by side, to check by eye -> _local/outputs/photo_fix/sheet_<n>.jpg

  python tools/photo_fix.py flags
  python tools/photo_fix.py crop
  python tools/photo_fix.py sheet

photo_fix.csv is the result: a later step turns the original photo (after EXIF rotation) by `angle` with PIL rotate(expand=True)
and cuts the box. The side that is "up" after turning is not known (the angle is between -45 and 45 degrees).
No photo is deleted or changed in place. Runs on a CPU (no torch).
"""
import argparse, io, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from borderline_review import ROOT, RES
from drawing_check import photos

OUT = os.path.join(ROOT, "_local", "outputs", "photo_fix")
BLACK, GREY, PATCH = 16, 3, 0.08          # near-black: every channel < 16; grey: within 3 of 128; corner patch: 8% of each side
NEED_CORNERS, NEED_GREY = 3, 0.2          # a photo is cropped from these values on
WORK = 320                                # longest side of the small copy the box is found on
MIN_KEPT = 0.5                            # the cut must keep half of the content (inside its convex outline)


def full(P, iid):
    from PIL import Image, ImageOps
    if iid in P.files: src = P.files[iid]
    elif iid in P.inzip: z, n = P.inzip[iid]; src = io.BytesIO(z.read(n))
    else: return None
    return ImageOps.exif_transpose(Image.open(src)).convert("RGB")


def small(im, px=WORK):
    s = im.copy(); s.thumbnail((px, px)); return np.asarray(s, dtype=np.int16)


def flag_numbers(a):
    """a: RGB array. Returns (black corners 0-4, grey share)."""
    h, w = a.shape[:2]; ph, pw = max(2, int(h * PATCH)), max(2, int(w * PATCH)); dark = a.max(axis=2) < BLACK
    corners = [dark[:ph, :pw], dark[:ph, -pw:], dark[-ph:, :pw], dark[-ph:, -pw:]]
    return int(sum(c.mean() > 0.9 for c in corners)), float((np.abs(a - 128).max(axis=2) <= GREY).mean())


def bad_mask(a):
    """Pixels that must not be in the crop: black or padding-grey areas that touch the border of the picture."""
    from scipy import ndimage as nd
    bad = np.zeros(a.shape[:2], bool)
    for m in (a.max(axis=2) < BLACK + 16, np.abs(a - 128).max(axis=2) <= GREY + 3):    # a little wider than the flag, for JPEG noise
        m = nd.binary_opening(m, iterations=1); lab, _ = nd.label(m)
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])); edge = edge[edge > 0]
        if len(edge):
            size = nd.sum(m, lab, edge); edge = edge[size >= 0.01 * m.size]              # only areas over 1% of the picture
            bad |= np.isin(lab, edge)
    return nd.binary_dilation(bad, iterations=2)


def largest_box(good):
    """Largest upright rectangle of True cells. Returns (x0, y0, x1, y1), end not included."""
    h, w = good.shape; height = np.zeros(w, int); best = (0, 0, 0, 0, 0)
    for y in range(h):
        height = np.where(good[y], height + 1, 0); stack = []
        for x in range(w + 1):
            cur = height[x] if x < w else 0; start = x
            while stack and stack[-1][1] >= cur:
                start, hh = stack.pop(); area = hh * (x - start)
                if area > best[0]: best = (area, start, y - hh + 1, x, y + 1)
            stack.append((start, cur))
    return best[1:]


def final():
    return pd.read_csv(os.path.join(RES, "final_list.csv"), keep_default_na=False)


def flags():
    F = final(); P = photos(); rows = []
    for iid, s, l in zip(F.id, F.source, F.label):
        im = full(P, iid)
        rows.append((iid, *(flag_numbers(small(im, 256)) if im is not None else (-1, -1.0)), s, l))
    G = pd.DataFrame(rows, columns=["id", "black_corners", "grey", "source", "class"])
    G.round(4).to_csv(os.path.join(RES, "photo_flags.csv"), index=False)
    print("photos:", len(G), "| not opened:", int((G.black_corners < 0).sum()))
    print("black corners:", G.black_corners.value_counts().sort_index().to_dict(), "| grey >=", NEED_GREY, ":", int((G.grey >= NEED_GREY).sum()))
    return G


def content_mask(a):
    """Largest connected area that is not black or grey padding."""
    from scipy import ndimage as nd
    lab, n = nd.label(~bad_mask(a))
    if n == 0: return np.zeros(a.shape[:2], bool)
    return lab == (1 + int(np.argmax(nd.sum(np.ones_like(lab), lab, range(1, n + 1)))))


def hull(m):
    """Convex outline of the content. Dark parts of the animal that touch the padding make the content uneven; the outline does not."""
    from PIL import Image, ImageDraw
    from scipy.spatial import ConvexHull
    ys, xs = np.nonzero(m)
    if len(xs) < 10: return m
    pts = np.c_[xs, ys]; v = pts[ConvexHull(pts).vertices]
    H = Image.new("L", (m.shape[1], m.shape[0]), 0); ImageDraw.Draw(H).polygon([tuple(map(float, q)) for q in v], fill=255)
    return np.asarray(H) > 127


def upright_angle(m):
    """Angle (degrees, -45 to 45) that makes the box around the outline smallest, and how full that box is (1 = a clean rectangle)."""
    from PIL import Image
    M = Image.fromarray((m * 255).astype(np.uint8))
    def area(t):
        bb = M.rotate(t, expand=True, resample=Image.NEAREST).getbbox()
        return (bb[2] - bb[0]) * (bb[3] - bb[1]) if bb else 10 ** 9
    best = min(np.arange(-45, 45.01, 1.0), key=area); best = min(np.arange(best - 1, best + 1.01, 0.25), key=area)
    if area(0) <= 1.03 * area(best): best = 0.0               # already upright: do not turn
    return float(best), float(m.sum() / area(best))


def crop():
    """Turned pictures are turned back upright first, then the largest clean rectangle is cut. A photo is left as it is
    when its dark area is not padding (night photo, collage: the content is not a rectangle) or too little would stay."""
    from PIL import Image
    G = pd.read_csv(os.path.join(RES, "photo_flags.csv")); F = final().set_index("id")
    todo = G[(G.black_corners >= NEED_CORNERS) | (G.grey >= NEED_GREY)]
    P = photos(); os.makedirs(os.path.join(OUT, "img"), exist_ok=True); rows = []
    for f in os.listdir(os.path.join(OUT, "img")): os.remove(os.path.join(OUT, "img", f))      # pictures of an older run
    for iid, bc, gr in zip(todo.id, todo.black_corners, todo.grey):
        from scipy import ndimage as nd
        im = full(P, iid); a = small(im); k = im.width / a.shape[1]; c0 = content_mask(a); m = hull(c0)
        solid = float(c0.sum() / max(1, m.sum()))                  # info only: low for night photos and for dark animals next to the padding
        best_angle, fill = upright_angle(m); options = []
        for angle in sorted({0.0, best_angle}):                  # straight cut, or turn upright then cut: keep the larger
            Mr = Image.fromarray((m * 255).astype(np.uint8)); Mr = Mr.rotate(angle, expand=True, resample=Image.NEAREST) if angle else Mr
            good = nd.binary_erosion(np.asarray(Mr) > 127, iterations=2); bx = largest_box(good)
            options.append(((bx[2] - bx[0]) * (bx[3] - bx[1]), angle, bx, good.shape[1]))
        _, angle, (x0, y0, x1, y1), gw = max(options)
        r = im.rotate(angle, expand=True, resample=Image.BICUBIC) if angle else im; kr = r.width / gw
        box = (int(np.ceil(x0 * kr)), int(np.ceil(y0 * kr)), int(np.floor(x1 * kr)), int(np.floor(y1 * kr)))
        w, h = box[2] - box[0], box[3] - box[1]; kept = w * h / max(1.0, m.sum() * k * k)
        if kept < MIN_KEPT or min(w, h) < 8: action = "none: too little would stay"
        else: action = "turned upright and cut" if angle else "cut"
        after = (bc, gr)
        if not action.startswith("none"):
            c = r.crop(box); c.save(os.path.join(OUT, "img", iid + ".jpg"), "JPEG", quality=95); after = flag_numbers(small(c, 256))
        rows.append((iid, action, bc, gr, im.width, im.height, angle, *box, round(solid, 3), round(min(kept, 1.0), 3), *after))
    C = pd.DataFrame(rows, columns=["id", "action", "black_corners", "grey", "w", "h", "angle", "x0", "y0", "x1", "y1", "solid", "kept", "black_corners_after", "grey_after"])
    C["why"] = np.where(C.black_corners >= NEED_CORNERS, "black corners", "grey block")
    C["source"] = C.id.map(F.source); C["label"] = C.id.map(F.label); C["drop"] = C.id.map(F["drop"])
    C.round(4).to_csv(os.path.join(RES, "photo_fix.csv"), index=False)
    L = C[C["drop"].eq("")]; ok = L[~L.action.str.startswith("none")]
    print("flagged:", len(C), "| still in the list:", len(L))
    print(pd.crosstab(L.action, L.label, margins=True).to_string())
    cw, ch = ok.x1 - ok.x0, ok.y1 - ok.y0; side = np.minimum(cw, ch); asp = np.maximum(cw, ch) / side
    print("fixed photos: share of the content kept: median", round(ok.kept.median(), 3), "min", round(ok.kept.min(), 3),
          "| still black corners >= 3:", int((ok.black_corners_after >= NEED_CORNERS).sum()), "| still grey:", int((ok.grey_after >= NEED_GREY).sum()),
          "| short side under 160 px:", int((side < 160).sum()), "| long side over 2.5 x short side:", int((asp > 2.5).sum()))
    return C


def sheet(per=40, px=150):
    from PIL import Image, ImageDraw
    C = pd.read_csv(os.path.join(RES, "photo_fix.csv"), keep_default_na=False); C = C[C["drop"].eq("")].sort_values(["action", "kept"]).reset_index(drop=True)
    P = photos(); cols = 8                                         # 4 pairs per row: before, after
    for f in os.listdir(OUT):
        if f.startswith("sheet_"): os.remove(os.path.join(OUT, f))
    for s in range(0, len(C), per):
        part = C.iloc[s:s + per]; rows = -(-len(part) // (cols // 2)); S = Image.new("RGB", (cols * px, rows * (px + 14)), "white"); D = ImageDraw.Draw(S)
        for j, r in enumerate(part.itertuples()):
            x, y = (j % (cols // 2)) * 2 * px, (j // (cols // 2)) * (px + 14); f = os.path.join(OUT, "img", r.id + ".jpg")
            pair = [full(P, r.id)] + ([Image.open(f)] if os.path.exists(f) else [])
            for t, im in enumerate(pair): im.thumbnail((px - 4, px - 4)); S.paste(im, (x + t * px + 2, y + 14))
            D.text((x + 2, y + 1), f"{s + j} {r.id} {r.label} {'NOT FIXED' if r.action.startswith('none') else f'kept {r.kept:.2f}'}", fill="black")
        S.save(os.path.join(OUT, f"sheet_{s // per}.jpg"), quality=85)
    print("sheets:", -(-len(C) // per), "in", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["flags", "crop", "sheet"]); a = ap.parse_args()
    {"flags": flags, "crop": crop, "sheet": sheet}[a.cmd]()
