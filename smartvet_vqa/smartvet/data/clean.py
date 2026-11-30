"""Remove non-cattle cues before any image reaches the model (same steps for train, val, test, external, app).

1. Resize so the long side is <= 1024 px (speed; the model uses 252-384 px anyway).
2. Overlaid text / watermarks: EasyOCR boxes (enlarged 15%) are inpainted (OpenCV Telea).
3. Whole-animal photos: crop to the union of COCO animal boxes (torchvision Faster R-CNN MobileNetV3, cow/sheep/horse).
   Close-ups (mouth, hoof, skin) usually have no animal box and are kept whole.
4. Quality features for the 'take a new photo' gate: blur, brightness, original size, share of image that was text.
Also writes a TEXT-ONLY copy (everything except the text boxes greyed) for the shortcut test.
Limitation: graphic logos without letters are not found by OCR; the crop removes many of them, not all.
"""
import re, numpy as np, pandas as pd, cv2
from pathlib import Path
from PIL import Image
from tqdm.auto import tqdm

DISEASE_WORDS = re.compile(r"fmd|foot|mouth|lumpy|lsd|skin|disease|virus|healthy|normal|vet", re.I)
ANIMALS = ("cow", "sheep", "horse")

def _detector():
    import torch
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights as W
    w = W.COCO_V1
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=w).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    ids = [w.meta["categories"].index(a) for a in ANIMALS]
    return m, ids

def clean_all(paths, out_dir, min_ocr_conf=0.2, min_box_score=0.5, max_side=1024, pad_text=0.15, pad_crop=0.10):
    import torch, easyocr
    out, txt_dir = Path(out_dir), Path(out_dir) / "text_only"
    out.mkdir(parents=True, exist_ok=True); txt_dir.mkdir(exist_ok=True)
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
    det, ids = _detector(); dev = next(det.parameters()).device
    rows = []
    for i, p in enumerate(tqdm(paths, desc="clean images (OCR mask + animal crop)")):
        im = Image.open(p).convert("RGB"); W0, H0 = im.size
        s = min(1.0, max_side / max(W0, H0))
        if s < 1: im = im.resize((round(W0 * s), round(H0 * s)), Image.BILINEAR)
        a = np.array(im); h, w = a.shape[:2]
        kc = max(1, int(0.12 * min(h, w)))                     # black corners = rotated copy or black borders
        black_corners = int(sum((c.max(-1) < 16).mean() > 0.8 for c in (a[:kc, :kc], a[:kc, -kc:], a[-kc:, :kc], a[-kc:, -kc:])))
        mask = np.zeros((h, w), np.uint8); words = []
        try:
            for b, t, c in reader.readtext(a[:, :, ::-1].copy(), canvas_size=1280):
                if c < min_ocr_conf: continue
                b = np.asarray(b, float); (x0, y0), (x1, y1) = b.min(0), b.max(0)
                dx, dy = (x1 - x0) * pad_text, (y1 - y0) * pad_text
                cv2.rectangle(mask, (int(max(0, x0 - dx)), int(max(0, y0 - dy))),
                              (int(min(w - 1, x1 + dx)), int(min(h - 1, y1 + dy))), 255, -1)
                words.append(t)
        except Exception as e:
            words.append(f"<ocr error {type(e).__name__}>")
        text_frac = float(mask.mean() / 255)
        if mask.any():
            t_only = np.full_like(a, 127); t_only[mask > 0] = a[mask > 0]
            Image.fromarray(t_only).save(txt_dir / f"{i:05d}.jpg", quality=95)
            a = cv2.inpaint(a, mask, 5, cv2.INPAINT_TELEA)
        with torch.no_grad():
            d = det([torch.from_numpy(a).permute(2, 0, 1).float().div(255).to(dev)])[0]
        k = torch.isin(d["labels"], torch.tensor(ids, device=dev)) & (d["scores"] >= min_box_score)
        bx = d["boxes"][k].cpu().numpy(); crop = 0; animal_frac = animal_px = 0.0
        if len(bx):
            x0, y0 = bx[:, :2].min(0); x1, y1 = bx[:, 2:].max(0)
            animal_frac = float((x1 - x0) * (y1 - y0) / (w * h))          # share of the photo covered by the animal(s)
            animal_px = float(min(x1 - x0, y1 - y0) / s)                   # animal size in ORIGINAL pixels
            dx, dy = (x1 - x0) * pad_crop, (y1 - y0) * pad_crop
            x0, y0, x1, y1 = int(max(0, x0 - dx)), int(max(0, y0 - dy)), int(min(w, x1 + dx)), int(min(h, y1 + dy))
            if (x1 - x0) * (y1 - y0) < 0.9 * w * h and min(x1 - x0, y1 - y0) >= 64:
                a = a[y0:y1, x0:x1]; crop = 1
        Image.fromarray(a).save(out / f"{i:05d}.jpg", quality=95)
        g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY); r = 512 / max(g.shape)
        g = cv2.resize(g, (max(1, round(g.shape[1] * r)), max(1, round(g.shape[0] * r))))
        txt = " ".join(words)
        rows.append({"path_clean": str(out / f"{i:05d}.jpg"),
                     "path_text_only": str(txt_dir / f"{i:05d}.jpg") if text_frac > 0 else "",
                     "ocr_text": txt, "has_text": int(text_frac > 0), "text_frac": text_frac,
                     "disease_word": int(bool(DISEASE_WORDS.search(txt))), "animal_box": int(len(bx) > 0), "cropped": crop,
                     "animal_frac": animal_frac, "animal_px": animal_px, "black_corners": black_corners,
                     "blur": float(cv2.Laplacian(g, cv2.CV_64F).var()), "brightness": float(g.mean()),
                     "short_side": int(min(W0, H0))})
    return pd.DataFrame(rows)

CATTLE_PROMPTS = ["a photo of a cow", "a photo of cattle or a buffalo", "a photo of a calf",
                  "a close-up photo of a cow's mouth, tongue or muzzle", "a close-up photo of a cow's hoof, foot or leg",
                  "a close-up photo of cow skin with lumps or wounds", "a close-up photo of a cow's eye, face or udder"]
OTHER_PROMPTS = ["a photo of a medicine box, bottle or packet", "a page of a book or a document with text",
                 "a diagram, chart or drawing", "a poster, advertisement or screenshot",
                 "a photo of a person without any animal", "a photo of an object, building or landscape without any animal"]

def noncattle_prob(paths, bs=64, model="openai/clip-vit-base-patch32"):
    """OFFLINE data-cleaning tool (not part of the phone model): zero-shot CLIP probability that an image is NOT
    cattle (medicine packet, book page, diagram, ...). Run on the ORIGINAL images. Unverified on this data:
    always look at the top-ranked images before trusting it."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, proc = CLIPModel.from_pretrained(model).to(dev).eval(), CLIPProcessor.from_pretrained(model)
    prompts, out = CATTLE_PROMPTS + OTHER_PROMPTS, []
    for i in tqdm(range(0, len(paths), bs), desc="non-cattle check (CLIP zero-shot)"):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        x = proc(text=prompts, images=ims, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            p = m(**x).logits_per_image.float().softmax(-1)
        out.append(p[:, len(CATTLE_PROMPTS):].sum(1).cpu())
    return torch.cat(out).numpy()

_MOUTH = re.compile(r"mouth|muzzle|tongue|\blips?\b|nose|nostril|dental|teeth|tooth|\bgums?\b|jaw|oral|saliva|drool", re.I)
_FEET = re.compile(r"hoof|hooves|\bfoot\b|\bfeet\b|\blegs?\b|claw|interdigital|coronary", re.I)
_BODY = re.compile(r"body|skin|neck|flank|\bback\b|\bsides?\b|udder|shoulder|\bhead\b|\bface\b|\beyes?\b|\bears?\b|"
                   r"abdomen|belly|\btail\b|hump|chest|thigh|rump|whole|standing|\bcows?\b", re.I)

def region_group(text):
    """Free-text region / file path -> 'mouth' | 'feet' | 'body' | '' (unknown). Mouth is checked first."""
    t = str(text)
    return "mouth" if _MOUTH.search(t) else "feet" if _FEET.search(t) else "body" if _BODY.search(t) else ""

# Messages shown to the farmer. Hard reasons (from gate_rules / cattle check) -> "take a new photo".
# Soft tips are added to an answer; region tips appear when the answer is Healthy or refer.
TIP_TEXT = {
    "blurry": "Photo is blurry: hold the phone still, tap the animal to focus, then take a new photo.",
    "too dark": "Photo is too dark: move the animal into daylight, then take a new photo.",
    "too bright": "Photo is too bright: keep the sun behind you, not behind the animal, then take a new photo.",
    "too small": "Photo resolution is too low: use the main camera at full resolution.",
    "mostly text": "Photo shows mostly a label or text: photograph the animal itself.",
    "does not look like cattle": "No cattle found: photograph the cow clearly and from close.",
    "move closer": "The animal is far away: move closer so the affected area fills most of the photo.",
    "rotated": "Photo looks rotated or has black borders: hold the phone upright and take a new photo.",
    "region_body": "A body photo cannot rule out FMD: also photograph the open mouth and the feet.",
    "region_mouth": "A mouth photo cannot rule out LSD: also photograph the feet and the skin of the neck and body.",
    "region_feet": "A foot photo cannot rule out LSD or mouth lesions: also photograph the open mouth and the body skin.",
}

def photo_tips(meta, region, decision, closer_frac=0.15, closer_px=250):
    """Soft tips per image ('|'-joined keys of TIP_TEXT). meta needs animal_box, animal_frac, animal_px, black_corners."""
    out = []
    for k in range(len(meta)):
        t = []
        if meta.animal_box.values[k] and (meta.animal_frac.values[k] < closer_frac or meta.animal_px.values[k] < closer_px):
            t.append("move closer")
        if meta.black_corners.values[k] >= 2: t.append("rotated")
        if decision[k] in ("Healthy", "refer") and region[k] in ("body", "mouth", "feet"): t.append("region_" + region[k])
        out.append("|".join(t))
    return np.array(out, dtype=object)

def gate_rules(meta, blur_min, text_max=0.30, dark=25, bright=230, min_side=150):
    """'Take a new photo' reasons from image quality alone (fixed rules + blur threshold fit on train)."""
    why = np.full(len(meta), "", dtype=object)
    for cond, name in [(meta.blur.values < blur_min, "blurry"), (meta.brightness.values < dark, "too dark"),
                       (meta.brightness.values > bright, "too bright"), (meta.short_side.values < min_side, "too small"),
                       (meta.text_frac.values > text_max, "mostly text")]:
        why[(why == "") & cond] = name
    return why

# ---------------------------------------------------------------------------------------------------------------
# 07c-G: phone cleaning options. clean_all above stays unchanged (it made every training image).

def crop_box(boxes, w, h, pad=0.10, min_side=64, max_area=0.9):
    """Same crop rule as clean_all: union of animal boxes + pad; None if no box, too small, or almost the whole photo."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    if not len(b): return None
    x0, y0 = b[:, :2].min(0); x1, y1 = b[:, 2:].max(0)
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    x0, y0, x1, y1 = int(max(0, x0 - dx)), int(max(0, y0 - dy)), int(min(w, x1 + dx)), int(min(h, y1 + dy))
    if (x1 - x0) * (y1 - y0) < max_area * w * h and min(x1 - x0, y1 - y0) >= min_side: return x0, y0, x1, y1
    return None

def _ssdlite():
    import torch
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights as W
    w = W.COCO_V1
    m = ssdlite320_mobilenet_v3_large(weights=w).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    return m, [w.meta["categories"].index(a) for a in ANIMALS]

def clean_variants(paths, out_dir, min_ocr_conf=0.2, frcnn_score=0.5, ssd_score=0.3, max_side=1024, pad_text=0.15):
    """Each photo in 6 versions: crop A = Faster R-CNN (as in training), B = SSDLite (small), C = no crop,
    each with text masked (_mask) or not (_nomask). A_mask = clean_all output (same steps).
    ssd_score 0.3 is fixed in advance (SSDLite scores are lower than Faster R-CNN scores).
    Returns one row per photo: path_<crop>_<mask> columns + seconds per step (reference only, measured on this machine)."""
    import time, torch, easyocr
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
    dets = {"A": _detector(), "B": _ssdlite()}
    thr = {"A": frcnn_score, "B": ssd_score}
    rows = []
    for i, p in enumerate(tqdm(paths, desc="clean variants (A/B/C x text mask)")):
        im = Image.open(p).convert("RGB"); W0, H0 = im.size
        s = min(1.0, max_side / max(W0, H0))
        if s < 1: im = im.resize((round(W0 * s), round(H0 * s)), Image.BILINEAR)
        raw = np.array(im); h, w = raw.shape[:2]; mask = np.zeros((h, w), np.uint8)
        t0 = time.time()
        try:
            for b, t, c in reader.readtext(raw[:, :, ::-1].copy(), canvas_size=1280):
                if c < min_ocr_conf: continue
                b = np.asarray(b, float); (x0, y0), (x1, y1) = b.min(0), b.max(0)
                dx, dy = (x1 - x0) * pad_text, (y1 - y0) * pad_text
                cv2.rectangle(mask, (int(max(0, x0 - dx)), int(max(0, y0 - dy))),
                              (int(min(w - 1, x1 + dx)), int(min(h - 1, y1 + dy))), 255, -1)
        except Exception:
            pass
        masked = cv2.inpaint(raw, mask, 5, cv2.INPAINT_TELEA) if mask.any() else raw
        r = {"ocr_s": time.time() - t0, "text_frac": float(mask.mean() / 255)}
        for tag, a in [("mask", masked), ("nomask", raw)]:
            for crop in ["A", "B"]:
                det, ids = dets[crop]; dev = next(det.parameters()).device; t0 = time.time()
                with torch.no_grad():
                    d = det([torch.from_numpy(a).permute(2, 0, 1).float().div(255).to(dev)])[0]
                k = torch.isin(d["labels"], torch.tensor(ids, device=dev)) & (d["scores"] >= thr[crop])
                bx = crop_box(d["boxes"][k].cpu().numpy(), w, h)
                if tag == "mask": r[f"{crop}_det_s"] = time.time() - t0
                r[f"{crop}_{tag}_cropped"] = int(bx is not None)
                c_ = a[bx[1]:bx[3], bx[0]:bx[2]] if bx else a
                f = out / f"{i:05d}_{crop}_{tag}.jpg"; Image.fromarray(c_).save(f, quality=95); r[f"path_{crop}_{tag}"] = str(f)
            f = out / f"{i:05d}_C_{tag}.jpg"; Image.fromarray(a).save(f, quality=95); r[f"path_C_{tag}"] = str(f)
        rows.append(r)
    return pd.DataFrame(rows)

def extra_views(path, out_prefix, zoom=0.7, tile=0.65):
    """Extra views of one cleaned photo for multi-view checking: centre zoom + 4 corner tiles. Returns 5 paths."""
    im = Image.open(path).convert("RGB"); w, h = im.size; outp = []
    zw, zh = int(w * zoom), int(h * zoom)
    boxes = [((w - zw) // 2, (h - zh) // 2, (w - zw) // 2 + zw, (h - zh) // 2 + zh)]
    tw, th = int(w * tile), int(h * tile)
    boxes += [(0, 0, tw, th), (w - tw, 0, w, th), (0, h - th, tw, h), (w - tw, h - th, w, h)]
    for j, b in enumerate(boxes):
        f = f"{out_prefix}_v{j}.jpg"; im.crop(b).save(f, quality=95); outp.append(f)
    return outp

# ---------------------------------------------------------------------------------------------------------------
# 07c-H: the PHONE pipeline (no OCR: text masking is only for the public training data). Every step is simple
# enough to copy exactly in Kotlin: long side <= 1024 -> SSDLite on a 320x320 bilinear resize -> crop -> views.
PHONE = {"max_side": 1024, "det_px": 320, "det_score": 0.3, "pad": 0.10, "min_side": 64, "max_area": 0.9, "zoom": 0.7,
         "animals": list(ANIMALS)}

def phone_load(path, max_side=1024):
    """Photo -> RGB uint8 array, long side <= max_side (PIL bilinear, as in training cleaning)."""
    im = Image.open(path).convert("RGB"); W0, H0 = im.size; s = min(1.0, max_side / max(W0, H0))
    if s < 1: im = im.resize((round(W0 * s), round(H0 * s)), Image.BILINEAR)
    return np.array(im)

def det_input(a, px=320):
    """Detector input (1, 3, px, px) float32 in [0, 1]: plain bilinear resize (cv2 INTER_LINEAR), no aspect keeping."""
    return (cv2.resize(a, (px, px), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255).transpose(2, 0, 1)[None].copy()

def phone_box(boxes, scores, labels, ids, w, h, px=320, score=0.3):
    """Detector output on the px x px input -> crop box in the photo (crop_box rule) or None."""
    k = np.isin(np.asarray(labels), ids) & (np.asarray(scores) >= score)
    b = np.asarray(boxes, float).reshape(-1, 4)[k] * np.array([w / px, h / px, w / px, h / px])
    return crop_box(b, w, h)

def phone_views(a, box, zoom=0.7):
    """3 views: crop (or whole photo if no box), whole photo, centre zoom of the crop."""
    crop = a[box[1]:box[3], box[0]:box[2]] if box else a
    h, w = crop.shape[:2]; zw, zh = int(w * zoom), int(h * zoom); x0, y0 = (w - zw) // 2, (h - zh) // 2
    return crop, a, crop[y0:y0 + zh, x0:x0 + zw]
