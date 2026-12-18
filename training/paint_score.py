"""Pixel-side Paint task evaluator for synthetic fixtures. No UI or input calls."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def score(before,after,points,swatch,tolerance=3):
    """Compare against reference geometry, using sampled swatch colour in the same theme."""
    if before.size!=after.size or len(points)<2 or not 1<=tolerance<=6:
        raise ValueError("Invalid reference")
    w,h = before.size
    if not all(0<=x<w and 0<=y<h for x,y in points):
        raise ValueError("Reference extends beyond the visible canvas")
    ref = Image.new("L",before.size)
    ImageDraw.Draw(ref).line(points,fill=255,width=1)
    def dilate(mask):
        return np.asarray(mask.filter(ImageFilter.MaxFilter(2*tolerance+1)))>0
    pixels = np.asarray(after.convert("RGB"),dtype=np.int16)
    delta = np.abs(pixels-np.asarray(before.convert("RGB"),dtype=np.int16)).max(axis=2)
    changed = delta>24
    color = np.abs(pixels-np.array(swatch,dtype=np.int16)).max(axis=2)<=60
    ink = Image.fromarray((changed&color).astype(np.uint8)*255)
    coverage = float(dilate(ink)[np.asarray(ref)>0].mean())
    excess = int((changed&~dilate(ref)).sum())
    n = int(changed.sum())
    precision = float((changed&color).sum()/max(n,1))
    return dict(coverage=coverage,excess_pixels=excess,colour_match=precision,
                accepted=coverage>=.90 and excess<=max(2,.01*n) and precision>=.65)
