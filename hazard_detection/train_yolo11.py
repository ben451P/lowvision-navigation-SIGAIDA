"""Fine-tune pretrained YOLO11n on the five-class COCO hazard-object subset."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
from pathlib import Path

import yaml


BASE = Path(__file__).resolve().parent
CLASS_NAMES = ["backpack", "suitcase", "chair", "couch", "dining table"]
PREVIOUS_WEIGHTS = BASE.parent / "week2b" / "models" / "yolo11n.pt"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def dataset_images(folder: Path) -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    if folder.is_file() and folder.suffix.lower() == ".txt":
        images = [Path(line.strip()) for line in folder.read_text(encoding="utf-8").splitlines() if line.strip()]
        if any(not p.is_absolute() for p in images):
            raise ValueError(f"Image list entries must be absolute paths: {folder}")
        if any(not p.is_file() or p.suffix.lower() not in extensions for p in images):
            raise ValueError(f"Image list contains a missing or unsupported image: {folder}")
        images = [p.resolve() for p in images]
        if len(images) != len(set(images)):
            raise ValueError(f"Duplicate images in list: {folder}")
        return images
    return sorted(p.resolve() for p in folder.rglob("*") if p.suffix.lower() in extensions)


def validate_dataset(data: Path) -> dict:
    """Reject wrong class mappings, missing labels, and overlapping image splits."""
    data = data.resolve()
    if not data.is_file():
        raise ValueError(f"Dataset YAML missing: {data}. Run prepare_coco.py first.")
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Dataset YAML must contain a mapping")
    names = config.get("names")
    if isinstance(names, dict):
        try:
            names = [names[i] for i in range(len(names))]
        except KeyError as exc:
            raise ValueError("Dataset class IDs must be contiguous from zero") from exc
    if names != CLASS_NAMES:
        raise ValueError(f"Expected names in this order: {CLASS_NAMES}; got {names}")
    if config.get("nc", len(CLASS_NAMES)) != len(CLASS_NAMES):
        raise ValueError("Dataset nc must agree with the five class names")
    root = Path(config.get("path", str(data.parent)))
    if not root.is_absolute():
        raise ValueError("Use an absolute dataset 'path' in YAML (prepare_coco.py does this)")
    root = root.resolve()
    splits = {}
    counts = {}
    for split in ("train", "val"):
        value = config.get(split)
        if not isinstance(value, str):
            raise ValueError(f"Dataset {split} must name an image directory or absolute-path image list")
        folder = (root / value).resolve()
        if not folder.is_dir() and not (folder.is_file() and folder.suffix.lower() == ".txt"):
            raise ValueError(f"Missing {split} image directory/list: {folder}")
        images = dataset_images(folder)
        if not images:
            raise ValueError(f"No images in {split}: {folder}")
        class_counts = [0] * len(CLASS_NAMES)
        for image in images:
            parts = list(image.parts)
            if "images" not in parts:
                raise ValueError(f"Expected YOLO images/<split> layout: {image}")
            # Replace the innermost images directory, matching YOLO's label layout.
            index = len(parts) - 1 - parts[::-1].index("images")
            parts[index] = "labels"
            label = Path(*parts).with_suffix(".txt")
            if not label.is_file():
                raise ValueError(f"Missing label file: {label}")
            for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                fields = line.split()
                try:
                    if len(fields) != 5:
                        raise ValueError()
                    class_id = int(fields[0])
                    cx, cy, width, height = map(float, fields[1:])
                    if not 0 <= class_id < len(CLASS_NAMES):
                        raise ValueError()
                    if not all(math.isfinite(n) for n in (cx, cy, width, height)):
                        raise ValueError()
                    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
                        raise ValueError()
                    if cx - width / 2 < -1e-6 or cy - height / 2 < -1e-6 or cx + width / 2 > 1 + 1e-6 or cy + height / 2 > 1 + 1e-6:
                        raise ValueError()
                except ValueError as exc:
                    raise ValueError(f"Invalid YOLO box at {label}:{line_number}") from exc
                class_counts[class_id] += 1
        if any(count == 0 for count in class_counts):
            raise ValueError(f"{split} must have at least one annotation for each class; counts={class_counts}")
        splits[split] = set(images)
        counts[split] = {"images": len(images), "boxes_by_class": dict(zip(CLASS_NAMES, class_counts))}
    if splits["train"] & splits["val"]:
        raise ValueError("Training and validation image paths overlap")
    # Native COCO image IDs also catch accidental copies across directories.
    if {p.name for p in splits["train"]} & {p.name for p in splits["val"]}:
        raise ValueError("Training and validation image filenames overlap")
    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "data" / "coco_hazards" / "data.yaml")
    parser.add_argument("--weights", default=str(PREVIOUS_WEIGHTS) if PREVIOUS_WEIGHTS.is_file() else "yolo11n.pt", help="Pretrained YOLO11 .pt checkpoint")
    parser.add_argument("--epochs", type=positive_int, default=30)
    parser.add_argument("--batch", type=positive_int, default=8)
    parser.add_argument("--imgsz", type=positive_int, default=640)
    parser.add_argument("--device", default="cpu", help="cpu, 0 (CUDA GPU), or mps")
    parser.add_argument("--workers", type=int, default=0, help="Zero is a safe Windows default")
    parser.add_argument("--threads", type=positive_int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=BASE / "runs" / "train")
    parser.add_argument("--name", default="yolo11n_coco_hazards")
    parser.add_argument("--check-data", action="store_true", help="Validate data and exit without loading a model")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.imgsz % 32:
        parser.error("--imgsz must be a multiple of 32")
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("--name must be a single directory name")
    try:
        counts = validate_dataset(args.data)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(json.dumps({"data": str(args.data.resolve()), "classes": CLASS_NAMES, "splits": counts}, indent=2))
    if args.check_data:
        return

    import torch
    from ultralytics import YOLO

    model = YOLO(args.weights, task="detect")
    if model.task != "detect":
        parser.error("--weights must be an object-detection checkpoint")
    torch.set_num_threads(args.threads)

    def set_threads(trainer):
        # Ultralytics initializes the device before this callback.
        torch.set_num_threads(args.threads)

    model.add_callback("on_train_start", set_threads)
    model.train(
        data=str(args.data.resolve()), epochs=args.epochs, batch=args.batch,
        imgsz=args.imgsz, device=args.device, workers=args.workers,
        project=str(args.project.resolve()), name=args.name, exist_ok=False,
        seed=args.seed, deterministic=True, pretrained=True, val=True,
        plots=False, close_mosaic=min(10, args.epochs),
    )
    trainer = model.trainer
    output = Path(trainer.save_dir)
    summary = {
        "weights_start": args.weights,
        "best_checkpoint": str(Path(trainer.best).resolve()),
        "last_checkpoint": str(Path(trainer.last).resolve()),
        "data": str(args.data.resolve()), "classes": CLASS_NAMES,
        "splits": counts, "epochs_requested": args.epochs,
        "device_requested": args.device, "seed": args.seed,
        "validation_metrics": {k: float(v) for k, v in trainer.metrics.items()},
        "scope": "Object detection; these boxes do not establish distance or path obstruction.",
        "evaluation_limit": "COCO is part of YOLO11's pretraining data; this validation is not an independent household benchmark.",
    }
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Fine-tuning complete. Best checkpoint: {summary['best_checkpoint']}")
    print(f"Run summary: {output / 'training_summary.json'}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
