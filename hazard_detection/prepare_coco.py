"""Prepare a bounded, reproducible five-class subset of official COCO 2017.

The official annotation archive is about 241 MB. Only selected JPEGs are
downloaded; native train2017 and val2017 are never mixed. This learns object
classes, not whether an object blocks a walking path.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import urllib.request
import zipfile

from PIL import Image
import yaml

BASE = Path(__file__).resolve().parent
# HTTPS path-style access to the official images.cocodataset.org S3 bucket.
# This avoids certificate problems with a dotted bucket's virtual-host URL.
SOURCE_ROOT = "https://s3.amazonaws.com/images.cocodataset.org"
ANNOTATIONS_URL = f"{SOURCE_ROOT}/annotations/annotations_trainval2017.zip"
CLASS_SPECS = ((27, "backpack"), (33, "suitcase"), (62, "chair"),
               (63, "couch"), (67, "dining table"))
CLASS_MAP = {source_id: index for index, (source_id, _) in enumerate(CLASS_SPECS)}
NAMES = [name for _, name in CLASS_SPECS]


def download(url: str, destination: Path) -> None:
    """Stream a download to a temporary file, replacing the target on success."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "SIGAIDA-hazards/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_metadata(archive: Path, split: str) -> dict:
    """Read one exact JSON member without extracting any archive paths."""
    if split not in {"train2017", "val2017"}:
        raise ValueError(f"Unsupported split: {split}")
    member = f"annotations/instances_{split}.json"
    with zipfile.ZipFile(archive) as zipped:
        info = zipped.getinfo(member)
        if info.file_size > 1024 * 1024 * 1024:
            raise ValueError(f"Annotation member exceeds 1 GB: {member}")
        with zipped.open(info) as stream:
            return json.load(stream)


def normalize_box(bbox: list, width: int, height: int) -> list[float]:
    """Convert COCO pixel xywh to clipped YOLO normalized center xywh."""
    if width <= 0 or height <= 0 or len(bbox) != 4:
        raise ValueError("Invalid image dimensions or bounding box")
    x, y, box_width, box_height = map(float, bbox)
    if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
        raise ValueError("Non-finite bounding box")
    if box_width <= 0 or box_height <= 0:
        raise ValueError("Non-positive bounding box")
    left, top = max(0.0, x), max(0.0, y)
    right, bottom = min(float(width), x + box_width), min(float(height), y + box_height)
    if right <= left or bottom <= top:
        raise ValueError("Bounding box lies outside the image")
    return [(left + right) / (2 * width), (top + bottom) / (2 * height),
            (right - left) / width, (bottom - top) / height]


def select_split(metadata: dict, split: str, per_class: int, seed: int) -> dict:
    """Select anchors per class, deduplicate images, retaining every target box."""
    if per_class < 1:
        raise ValueError("Images per class must be positive")
    categories = {category["id"]: category["name"] for category in metadata["categories"]}
    for source_id, name in CLASS_SPECS:
        if categories.get(source_id) != name:
            raise ValueError(f"COCO category {source_id} must be {name!r}")
    images = {image["id"]: image for image in metadata["images"]}
    if len(images) != len(metadata["images"]):
        raise ValueError("Duplicate COCO image IDs")
    boxes: dict[int, list[dict]] = defaultdict(list)
    crowd_images: set[int] = set()
    invalid_images: set[int] = set()
    for annotation in metadata["annotations"]:
        source_id = annotation["category_id"]
        if source_id not in CLASS_MAP:
            continue
        image_id = annotation["image_id"]
        if image_id not in images:
            raise ValueError(f"Annotation references missing image {image_id}")
        if annotation.get("iscrowd", 0):
            crowd_images.add(image_id)
            continue
        image = images[image_id]
        try:
            box = normalize_box(annotation["bbox"], image["width"], image["height"])
        except (ValueError, TypeError):
            invalid_images.add(image_id)
            continue
        boxes[image_id].append({"annotation_id": annotation["id"],
                                "coco_category_id": source_id,
                                "class_id": CLASS_MAP[source_id],
                                "bbox_normalized_cxcywh": box})
    excluded = crowd_images | invalid_images
    rng = random.Random(seed)
    selected: set[int] = set()
    anchors: dict[str, list[int]] = {}
    for source_id, name in CLASS_SPECS:
        candidates = sorted(image_id for image_id, rows in boxes.items()
                            if image_id not in excluded
                            and any(row["coco_category_id"] == source_id for row in rows))
        if len(candidates) < per_class:
            raise ValueError(f"{split} has only {len(candidates)} eligible {name} images; "
                             f"requested {per_class}")
        # Shuffle before slicing so smaller reruns with the same seed use a
        # nested subset, allowing their image downloads to be fully cached.
        rng.shuffle(candidates)
        anchors[name] = sorted(candidates[:per_class])
        selected.update(anchors[name])
    samples = []
    for image_id in sorted(selected):
        image = images[image_id]
        filename = image["file_name"]
        if not re.fullmatch(r"\d{12}\.jpg", filename):
            raise ValueError(f"Unsafe or unexpected COCO image filename: {filename!r}")
        samples.append({"image_id": image_id, "filename": filename,
                        "width": image["width"], "height": image["height"],
                        "license_id": image.get("license"),
                        "source_url": f"{SOURCE_ROOT}/{split}/{filename}",
                        "annotations": sorted(boxes[image_id], key=lambda row: row["annotation_id"])})
    return {"source_split": split, "selection_seed": seed,
            "anchor_images_per_class": per_class, "anchor_image_ids": anchors,
            "image_count": len(samples), "samples": samples,
            "excluded_target_crowd_image_count": len(crowd_images),
            "excluded_invalid_target_box_image_count": len(invalid_images),
            "licenses": metadata.get("licenses", [])}


def valid_image(path: Path, sample: dict) -> bool:
    try:
        with Image.open(path) as pixels:
            if pixels.size != (sample["width"], sample["height"]):
                return False
            pixels.load()
        return True
    except (OSError, ValueError):
        return False


def materialize_sample(root: Path, split: str, sample: dict) -> dict:
    disk_split = {"train2017": "train", "val2017": "val"}[split]
    image = root / "images" / disk_split / sample["filename"]
    label = root / "labels" / disk_split / f"{image.stem}.txt"
    if not valid_image(image, sample):
        download(sample["source_url"], image)
        if not valid_image(image, sample):
            raise ValueError(f"Downloaded image is corrupt or has incorrect dimensions: {image}")
    label.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(row["class_id"]) + " " + " ".join(f"{value:.10f}" for value in row["bbox_normalized_cxcywh"])
             for row in sample["annotations"]]
    label.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {**sample, "image_path": str(image.resolve()), "label_path": str(label.resolve()),
            "image_sha256": sha256(image), "label_sha256": sha256(label)}


def prepare(output: Path, train_per_class: int = 100, val_per_class: int = 20,
            seed: int = 42, workers: int = 4) -> dict:
    if train_per_class < 1 or val_per_class < 1 or workers < 1:
        raise ValueError("Per-class counts and download workers must be positive")
    root = output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "source" / "annotations_trainval2017.zip"
    if not archive.is_file():
        print("Downloading official COCO annotations (~241 MB)...", flush=True)
        download(ANNOTATIONS_URL, archive)
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"Cached annotations are not a valid ZIP archive: {archive}")
    splits = {}
    for split, count, split_seed in (("train2017", train_per_class, seed),
                                      ("val2017", val_per_class, seed + 1)):
        metadata = read_metadata(archive, split)
        splits[split] = select_split(metadata, split, count, split_seed)
        del metadata
    train_ids = {sample["image_id"] for sample in splits["train2017"]["samples"]}
    val_ids = {sample["image_id"] for sample in splits["val2017"]["samples"]}
    if train_ids & val_ids:
        raise ValueError("Native COCO training/validation IDs overlap")
    for split, selection in splits.items():
        print(f"Preparing {selection['image_count']} {split} images...", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            selection["samples"] = list(executor.map(
                lambda sample: materialize_sample(root, split, sample), selection["samples"]))
        selection["instance_counts"] = {
            name: sum(row["class_id"] == index for sample in selection["samples"]
                      for row in sample["annotations"])
            for index, name in enumerate(NAMES)}
    # Explicit lists prevent stale cached images from joining later selections.
    for split, filename in (("train2017", "train.txt"), ("val2017", "val.txt")):
        (root / filename).write_text("".join(sample["image_path"] + "\n"
                                             for sample in splits[split]["samples"]), encoding="utf-8")
    configuration = {"path": str(root), "train": "train.txt", "val": "val.txt",
                     "names": NAMES}
    (root / "data.yaml").write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")
    manifest = {
        "schema_version": "1.0", "dataset": "COCO 2017 five-class subset", "selection_seed": seed,
        "annotations_source_url": ANNOTATIONS_URL, "annotations_archive_sha256": sha256(archive),
        "dataset_yaml": str(root / "data.yaml"),
        "classes": [{"class_id": index, "coco_category_id": source_id, "name": name}
                    for index, (source_id, name) in enumerate(CLASS_SPECS)],
        "selection_method": "Seeded sampling of per-class anchor images; union deduplicated; all target instances retained",
        "splits": splits,
        "limitations": [
            "Per-class limits control anchor images, not total appearances or instance counts; images may contain multiple target classes.",
            "Images with any target-class iscrowd annotation or invalid target box are excluded entirely to avoid unlabeled target objects.",
            "This small positive-image subset has no additional target-negative images and is not restricted to indoor or floor-level views.",
            "COCO training images overlap COCO-pretrained YOLO training; native val2017 is held out from this fine-tuning run, not a new-domain test.",
            "Object annotations do not describe walking-path obstruction, distance, collision risk, or warning correctness.",
            "Annotations are CC BY 4.0; images have individual licenses recorded in the source metadata. See https://cocodataset.org/#termsofuse.",
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-per-class", type=int, default=100)
    parser.add_argument("--val-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=BASE / "data" / "coco_hazards")
    parser.add_argument("--download-workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.train_per_class, args.val_per_class, args.download_workers) < 1:
        parser.error("Per-class counts and download workers must be positive")
    manifest = prepare(args.output, args.train_per_class, args.val_per_class,
                       args.seed, args.download_workers)
    print(f"Dataset ready: {manifest['dataset_yaml']}")
    print("Image counts: " + ", ".join(f"{name}={split['image_count']}"
                                        for name, split in manifest["splits"].items()))


if __name__ == "__main__":
    main()
