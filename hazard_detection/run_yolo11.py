"""Run YOLO11 on an image, folder, video, or webcam and save annotations + JSON.

Examples (from the repository root):
  python hazard_detection/run_yolo11.py --source path/to/image.jpg
  python hazard_detection/run_yolo11.py --source path/to/images --device cpu
  python hazard_detection/run_yolo11.py --source path/to/clip.mp4 --vid-stride 2
  python hazard_detection/run_yolo11.py --source 0 --show --max-frames 300
  python hazard_detection/run_yolo11.py --source image.jpg --model runs/train/weights/best.pt

Detections are object candidates. Metric distance and physical danger are not inferred.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv", ".mpeg", ".mpg"}
TARGET_CATEGORIES = {
    "backpack": "portable_bag",
    "suitcase": "portable_bag",
    "chair": "chair_obstacle",
    "couch": "large_furniture",
    "dining table": "large_furniture",
}


def default_model() -> Path:
    for path in (BASE / "models" / "yolo11n.pt", ROOT / "week2b" / "models" / "yolo11n.pt"):
        if path.is_file():
            return path
    return BASE / "models" / "yolo11n.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_target_classes(names: dict | list) -> dict[int, str]:
    """Resolve by name: COCO's 80-class indices and remapped datasets both work."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    selected = {}
    seen_names = set()
    for class_id, name in items:
        canonical = str(name).strip().lower().replace("_", " ")
        if canonical in TARGET_CATEGORIES:
            if canonical in seen_names:
                raise ValueError(f"Checkpoint contains duplicate target class name: {canonical}")
            selected[int(class_id)] = canonical
            seen_names.add(canonical)
    missing = set(TARGET_CATEGORIES) - seen_names
    if missing:
        raise ValueError(f"Checkpoint is missing required classes: {', '.join(sorted(missing))}")
    return dict(sorted(selected.items()))


def parse_source(value: str) -> int | Path:
    path = Path(value).expanduser()
    if path.exists():
        return path.resolve()
    if value.isdecimal():
        return int(value)
    raise FileNotFoundError(f"Source does not exist: {value}")


def create_run_directory(requested: Path) -> Path:
    """Reserve a new directory rather than overwrite a previous inference run."""
    requested = requested.expanduser().resolve()
    for index in range(1, 100000):
        candidate = requested if index == 1 else requested.with_name(f"{requested.name}{index}")
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"Unable to reserve an output directory beside {requested}")


def detection_record(class_id: int, name: str, confidence: float, box: list[float], width: int, height: int) -> dict:
    normalized = [box[0] / width, box[1] / height, box[2] / width, box[3] / height]
    center_x = (normalized[0] + normalized[2]) / 2
    return {
        "class_id": class_id,
        "class_name": name,
        "candidate_category": TARGET_CATEGORIES[name],
        "confidence": round(confidence, 6),
        "bbox_xyxy_px": [round(float(value), 6) for value in box],
        "bbox_normalized_xyxy": [round(float(value), 6) for value in normalized],
        "image_direction": "left" if center_x < 1 / 3 else "right" if center_x >= 2 / 3 else "center",
        "distance_m": None,
        "distance_status": "unknown_no_metric_depth",
    }


def serialize_detections(result, targets: dict[int, str]) -> list[dict]:
    if result.boxes is None:
        return []
    height, width = result.orig_shape
    rows = zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist())
    ordered = sorted(rows, key=lambda row: (-row[2], int(row[1]), tuple(row[0])))
    return [detection_record(int(class_id), targets[int(class_id)], confidence, box, width, height)
            for box, class_id, confidence in ordered if int(class_id) in targets]


@dataclass
class MediaFrame:
    image: Any
    source: str
    media_id: str
    kind: str
    frame_index: int
    timestamp_ms: float | None
    source_fps: float | None


def iter_frames(source: int | Path, stride: int) -> Iterator[MediaFrame]:
    import cv2

    if isinstance(source, int):
        sources = [source]
    elif source.is_dir():
        sources = sorted((path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS), key=lambda path: path.name)
        if not sources:
            raise ValueError(f"No supported image or video files in {source}")
    else:
        sources = [source]
    for media_index, item in enumerate(sources, 1):
        camera = isinstance(item, int)
        stem = f"webcam_{item}" if camera else item.stem
        media_id = f"{media_index:04d}_{stem}"
        if not camera and item.suffix.lower() in IMAGE_EXTENSIONS:
            image = cv2.imread(str(item))
            if image is None:
                raise ValueError(f"Cannot read image: {item}")
            yield MediaFrame(image, str(item), media_id, "image", 1, None, None)
            continue
        if not camera and item.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported source extension: {item.suffix}")
        capture = cv2.VideoCapture(item if camera else str(item))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open {'webcam' if camera else 'video'}: {item}")
            reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
            source_fps = reported_fps if math.isfinite(reported_fps) and reported_fps > 0 else None
            frame_index = 0
            while True:
                success, image = capture.read()
                if not success:
                    if frame_index == 0:
                        raise ValueError(f"Source produced no readable frames: {item}")
                    break
                frame_index += 1
                if (frame_index - 1) % stride:
                    continue
                timestamp = None if camera or source_fps is None else round((frame_index - 1) / source_fps * 1000, 6)
                yield MediaFrame(image, str(item), media_id, "webcam" if camera else "video", frame_index, timestamp, source_fps)
        finally:
            capture.release()


def run(args) -> dict:
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    source = parse_source(args.source)
    checkpoint = args.model.expanduser().resolve()
    if not checkpoint.is_file():
        if checkpoint != default_model().resolve():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(checkpoint))  # Ultralytics downloads the named default YOLO11n asset if missing.
    if model.task != "detect":
        raise ValueError(f"An object-detection checkpoint is required; loaded task is {model.task}")
    targets = resolve_target_classes(model.names)
    output = create_run_directory(args.output)
    annotated = output / "annotated"
    annotated.mkdir()
    metadata = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(checkpoint), "model_sha256": sha256(checkpoint),
        "source": str(source),
        "target_classes": [{"class_id": class_id, "class_name": name, "candidate_category": TARGET_CATEGORIES[name]} for class_id, name in targets.items()],
        "settings": {"device": args.device, "imgsz": args.imgsz, "confidence_threshold": args.conf, "nms_iou_threshold": args.iou, "vid_stride": args.vid_stride, "max_frames": args.max_frames, "rect": False},
        "versions": {"python": platform.python_version(), "ultralytics": ultralytics.__version__, "torch": torch.__version__, "opencv": cv2.__version__},
        "schema_notes": {
            "class_id": "Index in this checkpoint's names mapping; do not assume the original COCO category_id or baseline class indices for fine-tuned checkpoints.",
            "bbox_xyxy_px": "[left, top, right, bottom] continuous pixel coordinates in the original frame.",
            "bbox_normalized_xyxy": "The same corners divided by original frame width and height.",
            "image_direction": "Box-center horizontal image thirds, not a measured world bearing.",
            "frame_index": "One-based source frame number; images have frame_index=1. With vid_stride>1, source frames are skipped.",
            "timestamp_ms": "For video, source frame number divided by reported source FPS; null for images/webcams or unknown FPS.",
            "video_output_fps": "Encoding playback rate: source FPS/vid_stride, or 30/vid_stride when FPS is unavailable; not a measured processing rate.",
            "scope": "Object candidates only. No metric distance, physical hazard classification, path obstruction, warning correctness, or accuracy metrics are inferred.",
        },
    }
    stream = iter_frames(source, args.vid_stride)
    writer, writer_media = None, None
    writer_size = None
    processed = 0
    status = "completed"
    failure = None
    json_path = output / "predictions.json"
    with json_path.open("w", encoding="utf-8") as report:
        report.write('{"metadata": ' + json.dumps(metadata, allow_nan=False) + ', "frames": [\n')
        try:
            for frame in stream:
                result = model.predict(frame.image, device=args.device, imgsz=args.imgsz, conf=args.conf,
                                       iou=args.iou, classes=list(targets), rect=False, verbose=False)[0]
                detections = serialize_detections(result, targets)
                image = result.plot()
                height, width = image.shape[:2]
                video_fps = None
                if frame.kind == "image":
                    if writer is not None:
                        writer.release()
                        writer, writer_media = None, None
                    media_path = annotated / f"{frame.media_id}.jpg"
                    if not cv2.imwrite(str(media_path), image):
                        raise OSError(f"Failed to write annotated image: {media_path}")
                else:
                    media_path = annotated / f"{frame.media_id}.mp4"
                    video_fps = (frame.source_fps or 30.0) / args.vid_stride
                    if writer_media != frame.media_id:
                        if writer is not None:
                            writer.release()
                        writer = cv2.VideoWriter(str(media_path), cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (width, height))
                        if not writer.isOpened():
                            raise OSError(f"Cannot create annotated video: {media_path}")
                        writer_media, writer_size = frame.media_id, (width, height)
                    if writer_size != (width, height):
                        raise ValueError(f"Source frame dimensions changed during video: {frame.source}")
                    writer.write(image)
                record = {
                    "processed_index": processed + 1, "source": frame.source, "source_kind": frame.kind,
                    "frame_index": frame.frame_index, "timestamp_ms": frame.timestamp_ms,
                    "width": width, "height": height, "source_fps": frame.source_fps,
                    "video_output_fps": video_fps, "annotated_media_path": media_path.relative_to(output).as_posix(),
                    "detections": detections,
                }
                if processed:
                    report.write(',\n')
                report.write(json.dumps(record, allow_nan=False))
                report.flush()  # Stream frames to disk; video/webcam memory use stays bounded.
                processed += 1
                if args.show:
                    cv2.imshow("SIGAIDA YOLO11 object candidates", image)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        status = "user_stop"
                        break
                if args.max_frames is not None and processed >= args.max_frames:
                    status = "frame_limit"
                    break
        except KeyboardInterrupt:
            status = "interrupted"
        except Exception as error:
            status, failure = "error", error
        finally:
            stream.close()
            if writer is not None:
                writer.release()
            if args.show:
                cv2.destroyAllWindows()
            summary = {"processed_frames": processed, "status": status, "actual_device": str(model.predictor.device) if model.predictor is not None else None, "output_directory": str(output)}
            if failure is not None:
                summary["error"] = str(failure)
            report.write('\n], "summary": ' + json.dumps(summary, allow_nan=False) + '}\n')
    print(json.dumps({**summary, "predictions_json": str(json_path)}, indent=2))
    if failure is not None:
        raise failure
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Image, folder of images/videos, video file, or webcam index (for example 0)")
    parser.add_argument("--model", type=Path, default=default_model(), help="Default: cached pretrained YOLO11n; accepts fine-tuned detection weights")
    parser.add_argument("--output", type=Path, default=BASE / "runs" / "predict", help="New run directory; existing names increment automatically")
    parser.add_argument("--device", default="cpu", help="Ultralytics device, for example cpu or 0 for the first CUDA GPU")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--vid-stride", type=int, default=1, help="Process every Nth video/webcam source frame")
    parser.add_argument("--max-frames", type=int, help="Stop after this many processed images/frames across the source")
    parser.add_argument("--show", action="store_true", help="Show annotations in an OpenCV window; q stops")
    args = parser.parse_args()
    if args.imgsz < 32 or args.vid_stride < 1 or (args.max_frames is not None and args.max_frames < 1):
        parser.error("imgsz must be >=32; vid-stride and max-frames must be positive")
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in (args.conf, args.iou)):
        parser.error("conf and iou must be finite numbers between 0 and 1")
    try:
        run(args)
    except Exception as error:
        print(f"Inference failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
