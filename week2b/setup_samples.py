"""Build a deterministic, annotated COCO128 smoke-test subset (not a benchmark)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent
COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
MODEL_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
TARGETS = {
    24: ("backpack", "portable_bag"),
    28: ("suitcase", "portable_bag"),
    56: ("chair", "chair_obstacle"),
    57: ("couch", "large_furniture"),
    60: ("dining table", "large_furniture"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_model(path: Path = BASE / "models" / "yolo11n.pt") -> Path:
    """Download the official default checkpoint, verifying the recorded asset hash."""
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.part")
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "SIGAIDA-week2b/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
        shutil.copyfileobj(response, out)
    if sha256(temporary) != MODEL_SHA256:
        raise ValueError("Official model download checksum differs from the recorded YOLO11n asset")
    temporary.replace(path)
    return path


def ensure_dataset(data_dir: Path) -> tuple[Path, Path]:
    archive = data_dir / "coco128.zip"
    dataset = data_dir / "coco128"
    data_dir.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
        temporary = archive.with_suffix(".zip.part")
        request = urllib.request.Request(COCO128_URL, headers={"User-Agent": "SIGAIDA-week2b/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out)
        temporary.replace(archive)
    if not (dataset / "images" / "train2017").is_dir():
        root = data_dir.resolve()
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                destination = (root / member.filename).resolve()
                if not destination.is_relative_to(root):
                    raise ValueError(f"Unsafe archive member: {member.filename}")
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f"Archive symlink is not supported: {member.filename}")
            zipped.extractall(root)
    return dataset, archive


def read_labels(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing ground-truth label: {path}")
    annotations = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Expected class cx cy width height at {path}:{number}")
        class_id = int(parts[0])
        center_x, center_y, width, height = map(float, parts[1:])
        if class_id in TARGETS:
            annotations.append({
                "class_id": class_id,
                "coco_class": TARGETS[class_id][0],
                "candidate_category": TARGETS[class_id][1],
                "bbox_normalized_cxcywh": [center_x, center_y, width, height],
            })
    return annotations


def path_for_manifest(path: Path) -> str:
    try:
        return path.resolve().relative_to(BASE).as_posix()
    except ValueError:
        return str(path.resolve())


def prepare(data_dir: Path, manifest_path: Path, per_class: int = 2, controls: int = 4) -> dict:
    dataset, archive = ensure_dataset(data_dir)
    image_dir = dataset / "images" / "train2017"
    label_dir = dataset / "labels" / "train2017"
    indexed = []
    excluded = []
    for path in sorted(image_dir.glob("*.jpg"), key=lambda entry: entry.name):
        labels_path = label_dir / f"{path.stem}.txt"
        if not labels_path.is_file():
            excluded.append({"filename": path.name, "reason": "missing label file; excluded rather than assuming negative ground truth"})
            continue
        labels = read_labels(labels_path)
        indexed.append((path, labels_path, labels))
    if not indexed:
        raise ValueError(f"No images found in {image_dir}")
    reasons: dict[str, list[str]] = {}
    for class_id, (class_name, _) in TARGETS.items():
        candidates = [row for row in indexed if any(label["class_id"] == class_id for label in row[2])]
        if len(candidates) < per_class:
            raise ValueError(f"Only {len(candidates)} images have {class_name}; {per_class} requested")
        for path, _, _ in candidates[:per_class]:
            reasons.setdefault(path.name, []).append(f"first {per_class} sorted available images containing class {class_id} ({class_name})")
    negative_rows = [row for row in indexed if not row[2]]
    if len(negative_rows) < controls:
        raise ValueError(f"Only {len(negative_rows)} target-class-negative images; {controls} requested")
    for path, _, _ in negative_rows[:controls]:
        reasons.setdefault(path.name, []).append(f"first {controls} sorted available images with no annotated target class")
    samples = []
    for path, labels_path, labels in indexed:
        if path.name not in reasons:
            continue
        pixels = cv2.imread(str(path))
        if pixels is None:
            raise ValueError(f"Unreadable image: {path}")
        height, width = pixels.shape[:2]
        for label in labels:
            cx, cy, bw, bh = label["bbox_normalized_cxcywh"]
            label["bbox_xyxy_px"] = [
                round((cx - bw / 2) * width, 6), round((cy - bh / 2) * height, 6),
                round((cx + bw / 2) * width, 6), round((cy + bh / 2) * height, 6),
            ]
        samples.append({
            "image_id": path.stem,
            "filename": path.name,
            "image_path": path_for_manifest(path),
            "label_path": path_for_manifest(labels_path),
            "image_sha256": sha256(path),
            "label_sha256": sha256(labels_path),
            "width": width,
            "height": height,
            "selection_reasons": reasons[path.name],
            "target_class_negative": not labels,
            "annotations": labels,
        })
    manifest = {
        "schema_version": "1.0",
        "dataset": "COCO128",
        "source_url": COCO128_URL,
        "archive_sha256": sha256(archive),
        "selection": {
            "method": "lexicographically first filenames based only on supplied ground-truth labels; union deduplicated",
            "images_requested_per_target_class": per_class,
            "target_class_negative_controls": controls,
            "prediction_based_selection": False,
        },
        "target_classes": [{"class_id": key, "coco_class": value[0], "candidate_category": value[1]} for key, value in TARGETS.items()],
        "limitations": [
            "COCO128 contains COCO training images and may overlap the YOLO pretrained model's training data; this is an integration smoke test, not held-out generalization evidence.",
            "Original YOLO labels are retained for the five target classes; crowded or overlapping objects may be ambiguous, and COCO128 text labels do not expose COCO iscrowd metadata.",
            "Target-class-negative means no supplied annotation for these five classes, not a safe scene or an absence of physical hazards.",
            "Ground truth describes objects, not path obstruction, collision risk, distance, warning correctness, or accessibility safety.",
        ],
        "sample_count": len(samples),
        "excluded_images": excluded,
        "samples": samples,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--manifest", type=Path, default=BASE / "sample_manifest.json")
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--controls", type=int, default=4)
    parser.add_argument("--download-model", action="store_true", help="Also download/verify the official default YOLO11n checkpoint if missing")
    args = parser.parse_args()
    if args.per_class < 1 or args.controls < 1:
        parser.error("--per-class and --controls must be positive")
    manifest = prepare(args.data_dir, args.manifest, args.per_class, args.controls)
    if args.download_model:
        ensure_model()
    print(f"Prepared {manifest['sample_count']} unique images: {args.manifest}")


if __name__ == "__main__":
    main()
