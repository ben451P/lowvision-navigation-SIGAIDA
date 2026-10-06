"""Run a reproducible CPU detection smoke test and export object-candidate JSON."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from setup_samples import BASE, MODEL_SHA256, MODEL_URL, TARGETS, ensure_model, prepare, sha256

ATTENTION_RECT = [0.25, 0.55, 0.75, 1.0]


def iou(a: list[float], b: list[float]) -> float:
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(predictions: list[dict], annotations: list[dict], threshold: float = 0.5) -> dict:
    """Same-class greedy one-to-one matching, predictions in descending confidence."""
    counts = {}
    matches = []
    unmatched_annotations = []
    for class_id in TARGETS:
        ground_truth = [(index, row) for index, row in enumerate(annotations) if row["class_id"] == class_id]
        detections = [(index, row) for index, row in enumerate(predictions) if row["class_id"] == class_id]
        detections.sort(key=lambda item: (-item[1]["confidence"], item[0]))
        remaining = {index for index, _ in ground_truth}
        tp = 0
        for prediction_index, detection in detections:
            best_index, best_overlap = None, -1.0
            for ground_truth_index, annotation in ground_truth:
                if ground_truth_index not in remaining:
                    continue
                overlap = iou(detection["bbox_xyxy_px"], annotation["bbox_xyxy_px"])
                if overlap > best_overlap:
                    best_index, best_overlap = ground_truth_index, overlap
            matched = best_index is not None and best_overlap >= threshold
            if matched:
                remaining.remove(best_index)
                tp += 1
            matches.append({
                "prediction_index": prediction_index,
                "class_id": class_id,
                "outcome": "TP" if matched else "FP",
                "ground_truth_index": best_index if matched else None,
                "matched_iou": round(best_overlap, 6) if matched else None,
            })
        counts[str(class_id)] = {"tp": tp, "fp": len(detections) - tp, "fn": len(remaining), "ground_truth_count": len(ground_truth)}
        unmatched_annotations.extend({"ground_truth_index": index, "class_id": class_id, "outcome": "FN"} for index in sorted(remaining))
    overall = {key: sum(row[key] for row in counts.values()) for key in ("tp", "fp", "fn", "ground_truth_count")}
    return {"per_class": counts, "overall": overall, "matches": matches, "unmatched_annotations": unmatched_annotations}


def candidate_from_box(class_id: int, confidence: float, bbox: list[float], width: int, height: int, attention: bool = True) -> dict:
    normalized = [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height]
    center_x = (normalized[0] + normalized[2]) / 2
    direction = "left" if center_x < 1 / 3 else "right" if center_x >= 2 / 3 else "center"
    row = {
        "class_id": class_id,
        "coco_class": TARGETS[class_id][0],
        "candidate_category": TARGETS[class_id][1],
        "confidence": round(confidence, 6),
        "bbox_xyxy_px": [round(value, 6) for value in bbox],
        "bbox_normalized_xyxy": [round(value, 6) for value in normalized],
        "image_direction": direction,
        "distance_m": None,
        "distance_status": "unknown_no_metric_depth",
    }
    if attention:
        x1, y1, x2, y2 = normalized
        rx1, ry1, rx2, ry2 = ATTENTION_RECT
        intersection = max(0.0, min(x2, rx2) - max(x1, rx1)) * max(0.0, min(y2, ry2) - max(y1, ry1))
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        row["attention_proxy"] = {
            "overlaps_lower_center_rectangle": intersection > 0,
            "bbox_fraction_overlapping": round(intersection / area, 6) if area else 0.0,
            "rectangle_normalized_xyxy": ATTENTION_RECT,
            "interpretation": "2D image attention proxy only; does not establish walkable path, physical obstruction, or danger",
        }
    return row


def serialize_result(result, width: int, height: int, attention: bool, include_all: bool) -> tuple[list[dict], list[dict] | None]:
    candidates, all_objects = [], [] if include_all else None
    if result.boxes is None:
        return candidates, all_objects
    # Tensor conversion and candidate mapping are included in pipeline timings.
    boxes = result.boxes.xyxy.cpu().tolist()
    classes = result.boxes.cls.cpu().tolist()
    confidences = result.boxes.conf.cpu().tolist()
    rows = sorted(zip(boxes, classes, confidences), key=lambda row: (-row[2], int(row[1]), tuple(row[0])))
    for box, raw_class_id, confidence in rows:
        class_id = int(raw_class_id)
        if all_objects is not None:
            all_objects.append({
                "class_id": class_id, "coco_class": result.names[class_id],
                "confidence": round(confidence, 6), "bbox_xyxy_px": [round(value, 6) for value in box],
                "bbox_normalized_xyxy": [round(box[index] / (width if index % 2 == 0 else height), 6) for index in range(4)],
            })
        if class_id in TARGETS:
            candidates.append(candidate_from_box(class_id, confidence, box, width, height, attention))
    return candidates, all_objects


def score_counts(counts: dict) -> dict:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    denominator = 2 * tp + fp + fn
    return {**counts, "precision": precision, "recall": recall, "f1": 2 * tp / denominator if denominator else None}


def timing_summary(values: list[float]) -> dict:
    return {"count": len(values), "median_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95)), "min_ms": min(values), "max_ms": max(values)}


def manifest_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else BASE / path


def load_inputs(manifest: Path, source: Path | None) -> tuple[list[dict], dict | None]:
    if source is not None:
        source = source.resolve()
        supported = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        paths = [source] if source.is_file() else sorted((path for path in source.iterdir() if path.suffix.lower() in supported), key=lambda path: path.name)
        if not paths:
            raise ValueError(f"No supported images found in {source}")
        return [{"image_id": f"{index:04d}_{path.stem}", "filename": path.name, "image_path": str(path), "image_sha256": sha256(path)} for index, path in enumerate(paths)], None
    raw_manifest = json.loads(manifest.read_text(encoding="utf-8"))
    return raw_manifest["samples"], raw_manifest


def draw_candidates(pixels, candidates: list[dict], attention: bool):
    annotated = pixels.copy()
    height, width = annotated.shape[:2]
    if attention:
        x1, y1, x2, y2 = ATTENTION_RECT
        cv2.rectangle(annotated, (int(x1 * width), int(y1 * height)), (int(x2 * width) - 1, int(y2 * height) - 1), (220, 180, 0), 1)
    for row in candidates:
        x1, y1, x2, y2 = map(lambda value: int(round(value)), row["bbox_xyxy_px"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 210, 60), 2)
        label = f"{row['coco_class']} {row['confidence']:.2f} {row['image_direction']} | distance unknown"
        cv2.putText(annotated, label, (max(0, x1), max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 210, 60), 1, cv2.LINE_AA)
    caption = "Object candidates only | rectangle: 2D attention proxy" if attention else "Object candidates only | distance unknown"
    cv2.putText(annotated, caption, (5, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return annotated


def run(args) -> None:
    import torch
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    np.random.seed(0)
    try:
        torch.set_num_interop_threads(args.threads)
    except RuntimeError as error:
        if torch.get_num_interop_threads() != args.threads:
            raise RuntimeError("PyTorch interop threads cannot be changed after parallel work starts; run this evaluator in a fresh process") from error
    cv2.setNumThreads(args.threads)
    if args.prepare:
        prepare(BASE / "data", args.manifest)
        if args.model.resolve() == (BASE / "models" / "yolo11n.pt").resolve():
            ensure_model(args.model)
    samples, manifest = load_inputs(args.manifest, args.source)
    if not args.model.is_file():
        raise FileNotFoundError(f"Model weights missing: {args.model}. Download official yolo11n.pt into week2b/models first.")
    model = YOLO(str(args.model))
    for class_id, (class_name, _) in TARGETS.items():
        if model.names.get(class_id) != class_name:
            raise ValueError(f"Checkpoint class {class_id} is not COCO '{class_name}'; this prototype requires the stated COCO class mapping")
    settings = {
        "device": "cpu", "imgsz": args.imgsz, "conf": args.conf, "iou": args.nms_iou,
        "rect": False, "verbose": False, "augment": False, "max_det": 300,
    }
    first = cv2.imread(str(manifest_path(samples[0]["image_path"])))
    if first is None:
        raise ValueError(f"Unreadable image: {samples[0]['image_path']}")
    # Ultralytics select_device() resets CPU threads during predictor setup.
    # Initialize once outside measurement, then restore the requested setting.
    model.predict(first, **settings)
    torch.set_num_threads(args.threads)
    for _ in range(args.warmup):
        model.predict(first, **settings)
    if torch.get_num_threads() != args.threads:
        raise RuntimeError("Effective PyTorch thread count changed during warmup")
    args.output.mkdir(parents=True, exist_ok=True)
    annotated_dir = args.output / "annotated"
    annotated_dir.mkdir(exist_ok=True)
    output_images = []
    timing_records = []
    overall_counts = {key: 0 for key in ("tp", "fp", "fn", "ground_truth_count")}
    class_counts = {str(class_id): overall_counts.copy() for class_id in TARGETS}
    for sample in samples:
        path = manifest_path(sample["image_path"])
        if sha256(path) != sample["image_sha256"]:
            raise ValueError(f"Image checksum changed: {path}")
        if manifest is not None and sha256(manifest_path(sample["label_path"])) != sample["label_sha256"]:
            raise ValueError(f"Label checksum changed: {sample['label_path']}")
        pixels = cv2.imread(str(path))
        if pixels is None:
            raise ValueError(f"Unreadable image: {path}")
        height, width = pixels.shape[:2]
        if manifest is not None and (width != sample["width"] or height != sample["height"]):
            raise ValueError(f"Image dimensions disagree with manifest: {path}")
        candidates, all_objects = [], None
        for repeat in range(args.repeats):
            if torch.get_num_threads() != args.threads:
                raise RuntimeError("Effective PyTorch thread count changed before a timed inference")
            started = time.perf_counter()
            result = model.predict(pixels, **settings)[0]
            current_candidates, current_objects = serialize_result(result, width, height, args.attention_proxy, args.include_all)
            pipeline_ms = (time.perf_counter() - started) * 1000
            if torch.get_num_threads() != args.threads:
                raise RuntimeError("Effective PyTorch thread count changed during a timed inference")
            timing_records.append({
                "image_id": sample["image_id"], "repeat": repeat + 1,
                "inference_ms": float(result.speed["inference"]),
                "preprocess_ms": float(result.speed["preprocess"]),
                "postprocess_ms": float(result.speed["postprocess"]),
                "pipeline_ms": pipeline_ms,
            })
            if repeat == 0:
                candidates, all_objects = current_candidates, current_objects
        image_record = {
            "image_id": sample["image_id"], "filename": sample["filename"],
            "image_sha256": sample["image_sha256"], "width": width, "height": height,
            "candidate_count": len(candidates), "hazard_candidates": candidates,
        }
        if all_objects is not None:
            image_record["all_object_detections"] = all_objects
        if manifest is not None:
            matched = match_detections(candidates, sample["annotations"], args.match_iou)
            image_record["object_detection_evaluation"] = matched
            image_record["target_class_negative"] = sample["target_class_negative"]
            for key in overall_counts:
                overall_counts[key] += matched["overall"][key]
            for class_id in class_counts:
                for key in overall_counts:
                    class_counts[class_id][key] += matched["per_class"][class_id][key]
        output_images.append(image_record)
        annotated_path = annotated_dir / f"{sample['image_id']}.jpg"
        if not cv2.imwrite(str(annotated_path), draw_candidates(pixels, candidates, args.attention_proxy)):
            raise OSError(f"Failed to write annotation: {annotated_path}")
    versions = {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__, "opencv": cv2.__version__, "numpy": np.__version__}
    model_digest = sha256(args.model)
    official_model = model_digest == MODEL_SHA256
    metadata = {
        "schema_version": "1.0", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {"path": str(args.model.resolve()), "sha256": model_digest, "family": "YOLO11n pretrained" if official_model else "user-supplied COCO-class checkpoint; model family unverified", "source_url": MODEL_URL if official_model else None, "official_asset_checksum_verified": official_model},
        "manifest_sha256": sha256(args.manifest) if manifest is not None else None,
        "source": "COCO128 deterministic smoke-test subset" if manifest is not None else "user-supplied images; annotations unavailable",
        "dataset_provenance": {"source_url": manifest["source_url"], "archive_sha256": manifest["archive_sha256"]} if manifest is not None else None,
        "versions": versions,
        "hardware": {"processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"), "platform": platform.platform(), "cpu_count_logical": os.cpu_count(), "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(), "opencv_threads": cv2.getNumThreads()},
        "settings": {**settings, "random_seed": 0, "threads_requested": args.threads, "cold_predictor_initialization_passes": 1, "warmup_passes": args.warmup, "repeats_per_image": args.repeats, "match_iou": args.match_iou, "attention_proxy": args.attention_proxy, "include_all_object_detections": args.include_all},
        "candidate_schema": {
            "class_id": "Zero-based YOLO COCO class index; differs from the original COCO dataset category_id numbering.",
            "hazard_candidates": "Object detections in five chosen COCO classes, mapped to application candidate categories; no confirmed physical hazard or warning is inferred.",
            "bbox_xyxy_px": "Continuous pixel coordinates [left, top, right, bottom] in the original image; not the resized model tensor.",
            "bbox_normalized_xyxy": "The same corners divided by original width and height.",
            "image_direction": "Bounding-box center in left/center/right horizontal image thirds; not a measured world bearing.",
            "distance_m": "Always null: this monocular pretrained detector has no calibrated metric depth.",
            "attention_proxy": "Optional intersection with normalized [0.25, 0.55, 0.75, 1.0] lower-center rectangle; only 2D attention, not evidence of path obstruction or danger.",
        },
        "limitations": manifest["limitations"] if manifest is not None else ["No ground-truth labels: precision, recall, F1, TP, FP, and FN are not computed.", "Object candidates and 2D attention overlap do not establish safety, distance, physical hazards, or warning correctness."],
    }
    predictions = {"metadata": metadata, "images": output_images}
    metrics = {
        "metadata": metadata,
        "sample_count": len(samples),
        "evaluation_scope": "Filtered object detection for YOLO COCO class indices 24, 28, 56, 57, 60; does not evaluate hazards or warnings",
        "object_detection": {
            "computed": manifest is not None,
            "matching": "Same-class, one-to-one, descending-confidence greedy matching at stated IoU threshold; unmatched predictions FP, unmatched annotations FN",
            "iou_threshold": args.match_iou,
            "overall": score_counts(overall_counts) if manifest is not None else None,
            "per_class": [{"class_id": int(class_id), "coco_class": TARGETS[int(class_id)][0], **score_counts(counts)} for class_id, counts in class_counts.items()] if manifest is not None else None,
            "mAP": None,
            "mAP_note": "Not computed: single-threshold subset precision/recall/F1 is not mAP.",
        },
        "timing": {
            "method": "One cold predictor initialization pass excluded; requested CPU thread count restored afterward and verified; configured warmup passes excluded; repeated sequential batch-size-one CPU runs; in-memory images; wall-clock pipeline includes preprocessing, model, postprocessing, tensor conversion, and JSON candidate mapping; excludes disk I/O and drawing.",
            "inference_only": timing_summary([row["inference_ms"] for row in timing_records]),
            "pipeline": timing_summary([row["pipeline_ms"] for row in timing_records]),
            "p95_method": "numpy.percentile linear interpolation over all repeated sample timings; exploratory latency estimate from a small sample",
            "records": timing_records,
        },
    }
    (args.output / "predictions.json").write_text(json.dumps(predictions, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"sample_count": len(samples), "object_detection": metrics["object_detection"]["overall"], "inference_only": metrics["timing"]["inference_only"], "pipeline": metrics["timing"]["pipeline"], "output": str(args.output.resolve())}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Download/extract COCO128 and default YOLO11n if needed; rebuild deterministic manifest")
    parser.add_argument("--manifest", type=Path, default=BASE / "sample_manifest.json")
    parser.add_argument("--source", type=Path, help="Arbitrary image or image directory; no ground-truth metrics")
    parser.add_argument("--model", type=Path, default=BASE / "models" / "yolo11n.pt")
    parser.add_argument("--output", type=Path, default=BASE / "outputs")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--include-all", action="store_true")
    parser.add_argument("--no-attention-proxy", action="store_false", dest="attention_proxy", default=True)
    args = parser.parse_args()
    if args.threads < 1 or args.warmup < 0 or args.repeats < 1 or args.imgsz < 32:
        parser.error("Invalid threads, warmup, repeats, or image size")
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in (args.conf, args.nms_iou, args.match_iou)):
        parser.error("Confidence and IoU values must be finite and between 0 and 1")
    if args.source is not None and args.prepare:
        parser.error("Use --source or --prepare, not both")
    run(args)


if __name__ == "__main__":
    main()
