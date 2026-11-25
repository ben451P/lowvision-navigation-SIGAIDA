"""Image preparation shared by the stage, demos, and crop evaluations."""
from __future__ import annotations

from PIL import Image, ImageFilter, ImageOps

def open_image(path: str) -> Image.Image:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def center_crop(im: Image.Image, frac: float = 0.6) -> Image.Image:
    w, h = im.size
    cw, ch = int(w * frac), int(h * frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    return im.crop((left, top, left + cw, top + ch))


def box_crop(im: Image.Image, box, pad: float = 0.1) -> Image.Image:
    x0, y0, x1, y1 = box
    w, h = im.size
    bw, bh = x1 - x0, y1 - y0
    x0 = max(0, x0 - pad * bw); y0 = max(0, y0 - pad * bh)
    x1 = min(w, x1 + pad * bw); y1 = min(h, y1 + pad * bh)
    return im.crop((int(x0), int(y0), int(x1), int(y1)))


def blank_background(crop: Image.Image, mask: Image.Image, grey=(124, 124, 124)) -> Image.Image:
    """Keep the object, replace the background with flat grey (mask: L image, same size as the crop, >127 = object)."""
    m = mask.convert("L").point(lambda v: 255 if v > 127 else 0).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(2))
    return Image.composite(crop.convert("RGB"), Image.new("RGB", crop.size, grey), m)
