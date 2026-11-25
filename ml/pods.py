"""PODS image loading and ground-truth crop preparation for recognition experiments."""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from ml.images import blank_background, box_crop

PODS = str(Path(__file__).resolve().parent / "data" / "pods")


def load_split(name, columns=("image", "mask", "label", "scene_type")):
    import pandas as pd
    import pyarrow.parquet as pq

    files = sorted((Path(PODS) / "data").glob(f"{name}-*.parquet"))
    if not files:
        raise FileNotFoundError("PODS is missing. Run: bash ml/download_data.sh pods")
    return pd.concat([pq.read_table(p, columns=list(columns)).to_pandas() for p in files], ignore_index=True)


def decode(value):
    return Image.open(io.BytesIO(value["bytes"])).convert("RGB")


def decode_mask(value):
    return Image.open(io.BytesIO(value["bytes"])).convert("L").point(lambda v: 255 if v > 127 else 0)


def mask_box(value):
    return decode_mask(value).getbbox()


def paired_crops(image, mask):
    """Same padded box, with background retained or blanked using the supplied mask."""
    box = mask.getbbox()
    return box_crop(image, box), box_crop(blank_background(image, mask), box)
