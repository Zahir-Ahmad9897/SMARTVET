"""Blur of text areas for the photo list v1 (gate 1.3), PIL only.

Boxes are relative to the photo as used (after its fix): [x0, y0, x1, y1] as shares of width and height (0..1), so the
same box fits the photo at any size. The plan comes from tools/text_clean.py (results/cross_check_v1/mask_plan.csv):
real text boxes on the kept text photos, and decoy boxes of the same shapes on random photos of every class, so a
blurred patch does not tell the class.
"""
import json

from PIL import ImageFilter


def blur_boxes(im, boxes, strength=0.35):
    """Strong Gaussian blur inside each relative box. strength = blur radius as a share of the box's short side."""
    if isinstance(boxes, str):
        boxes = json.loads(boxes)
    im = im.copy(); W, H = im.size
    for x0, y0, x1, y1 in boxes:
        b = (max(0, int(x0 * W)), max(0, int(y0 * H)), min(W, int(round(x1 * W))), min(H, int(round(y1 * H))))
        if b[2] - b[0] < 2 or b[3] - b[1] < 2:
            continue
        r = max(6, strength * min(b[2] - b[0], b[3] - b[1]))
        im.paste(im.crop(b).filter(ImageFilter.GaussianBlur(r)).filter(ImageFilter.GaussianBlur(r)), b[:2])
    return im
