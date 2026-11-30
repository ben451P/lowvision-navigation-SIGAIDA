"""Shared contract for the SIGAIDA YOLOE export."""

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path

# Constant values that would be reused later.
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CHECKPOINT_NAME = "yoloe-26n-seg.pt"
VOCAB_NAME = "sigaida_vocab_v3.npz"
ONNX_NAME = "yoloe-26n-seg.onnx"
ULTRALYTICS_VERSION = "8.4.189"

# Current classes being detected.
CLASSES = (
    "person", "chair", "table", "door", "towel", "backpack", "stairs", "curb",
    "pole", "bicycle", "car", "crosswalk", "trash can", "traffic cone", "elevator", 
    "water bottle", "phone", "keys", "wallet", "mug", "eyeglasses", "shoes", "umbrella",
)

# Model prompts can differ from the stable class names returned to the app.
TEXT_PROMPT_OVERRIDES = {
    "phone": "cell phone",
    "wallet": "leather wallet",
    "eyeglasses": "reading glasses",
    "shoes": "pair of shoes",
}
TEXT_PROMPTS = tuple(TEXT_PROMPT_OVERRIDES.get(label, label) for label in CLASSES)

EXPORT_SETTINGS = {
    "format": "onnx", "imgsz": 640, "batch": 1, "dynamic": False,
    "nms": False, "simplify": False, "device": "cpu", "opset": 18, "quantize": None,
}


def models_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    return parser


def require_file(path, description):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")
    return path


def validate_classes(names, allow_legacy=False):
    if isinstance(names, dict):
        if set(names) != set(range(len(names))):
            raise ValueError("Model vocabulary has unexpected class IDs; rerun preparation")
        names = [names[i] for i in range(len(names))]
    if list(names) != list(CLASSES) and not (allow_legacy and list(names) == list(CLASSES[:15])):
        raise ValueError("Model vocabulary differs from model_config.CLASSES; rerun preparation")


def check_ultralytics_version():
    actual = version("ultralytics")
    if actual != ULTRALYTICS_VERSION:
        raise RuntimeError(f"Expected ultralytics=={ULTRALYTICS_VERSION}, found {actual}")


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
