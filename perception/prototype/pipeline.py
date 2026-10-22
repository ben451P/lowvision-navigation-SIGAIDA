"""Week 4: photo + object descriptions -> labeled image + reproducible results.

This Python prototype is the prompt-testing baseline for the native C++ pipeline.
No training is performed. Model and text-encoder files download on first use.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import tempfile
import time


DEFAULT_MODEL = "yoloe-26n-seg.pt"


def parse_prompts(value: str | list[str]) -> list[str]:
    """Keep descriptions and their class IDs in a stable order."""
    parts = value.split(",") if isinstance(value, str) else value
    prompts = []
    for part in parts:
        label = part.strip()
        if label and label.casefold() not in {p.casefold() for p in prompts}:
            prompts.append(label)
    if not prompts:
        raise ValueError('Enter at least one object name, for example "chair,towel,hat".')
    return prompts


def validate_settings(confidence: float, image_size: int) -> None:
    if not math.isfinite(confidence) or not 0 < confidence <= 1:
        raise ValueError("Confidence must be greater than 0 and at most 1.")
    if image_size < 32 or image_size % 32:
        raise ValueError("Image size must be a positive multiple of 32, such as 640.")


def run_pipeline(
    image_path: str | Path,
    descriptions: str | list[str] = "chair,towel,hat",
    confidence: float = 0.25,
    output_root: str | Path = "results",
    model_name: str = DEFAULT_MODEL,
    device: str = "cpu",
    image_size: int = 640,
    model=None,
) -> dict:
    """Run one image. Pass a loaded model to reuse it across Colab experiments.

    Each call applies the new descriptions, including when reusing the model.
    Boxes are returned in original-image pixels as [left, top, right, bottom].
    The returned scores are model scores, not calibrated probabilities.
    """
    prompts = parse_prompts(descriptions)
    validate_settings(confidence, image_size)
    source = Path(image_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Photo not found: {source}")

    import cv2

    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot read this photo. Use a JPG or PNG (convert HEIC first).")

    started = time.perf_counter()
    if model is None:
        from ultralytics import YOLOE

        print("Loading YOLOE. The first run downloads model files and may take a few minutes.")
        model = YOLOE(model_name)
    else:
        # Report the actual supplied checkpoint instead of silently claiming the default.
        checkpoint = getattr(model, "ckpt_path", None)
        if checkpoint:
            model_name = str(checkpoint)

    print(f"Looking for: {', '.join(prompts)} | confidence threshold: {confidence}")
    model.set_classes(prompts)
    result = model.predict(
        source=image,
        conf=confidence,
        imgsz=image_size,
        rect=False,
        device=device,
        verbose=False,
        save=False,
    )[0]
    elapsed = time.perf_counter() - started

    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            detections.append({
                "label": result.names[class_id],
                "class_id": class_id,
                "confidence": float(box.conf.item()),
                "box_xyxy": [float(v) for v in box.xyxy[0].cpu().tolist()],
            })

    root = Path(output_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    # Unique folders preserve earlier photos, prompts, and thresholds for comparison.
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    annotated = run_dir / "annotated.jpg"
    if not cv2.imwrite(str(annotated), result.plot(masks=False)):
        raise OSError(f"Could not save result image to {annotated}")

    record = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_filename": source.name,
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "image_width": image.shape[1],
        "image_height": image.shape[0],
        "model": Path(model_name).name,
        "prompts": prompts,
        "confidence_threshold": confidence,
        "image_size": image_size,
        "device": device,
        "python_version": platform.python_version(),
        "ultralytics_version": version("ultralytics"),
        "torch_version": version("torch"),
        "opencv_version": cv2.__version__,
        "processing_ms": {k: float(v) for k, v in result.speed.items()},
        "run_seconds_including_model_setup": round(elapsed, 3),
        "box_format": "xyxy_original_image_pixels",
        "detection_count": len(detections),
        "detections": detections,
        "annotated_image": "annotated.jpg",
        "human_review": {
            "correct_detections": "",
            "incorrect_labels_or_boxes": "",
            "missed_objects": "",
            "lighting_blur_or_occlusion": "",
        },
    }
    record_file = run_dir / "detections.json"
    record_file.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")

    lines = [
        "# Detection experiment", "",
        f"Photo: {source.name}", f"Model: {Path(model_name).name}",
        f"Requested objects: {', '.join(prompts)}",
        f"Confidence threshold: {confidence}",
        f"Detections: {len(detections)}", "",
    ]
    for detection in detections:
        lines.append(f"- {detection['label']}: score {detection['confidence']:.3f}")
    if not detections:
        lines.append("No predictions passed this threshold. This does not prove the objects are absent.")
    lines += [
        "", "![Labeled result](annotated.jpg)", "",
        "## Fill in after looking at the photo", "",
        "- Correct detections:", "- Incorrect labels or boxes:", "- Missed objects:",
        "- Lighting, blur, or hidden objects:", "",
        "Scores are model confidence scores, not verified probabilities of correctness.",
        "Timing is from this computer and includes no phone benchmark.",
        "This run changes the requested categories; it does not train or learn new weights.", "",
    ]
    (run_dir / "review.md").write_text("\n".join(lines))

    print(f"Found {len(detections)} object(s). Results saved in: {run_dir}")
    for detection in detections:
        print(f"  {detection['label']}: {detection['confidence']:.3f}")
    if not detections:
        print("No detections. Keep this result; try a clearer photo or a different threshold.")
    return {"directory": str(run_dir), "image": str(annotated),
            "json": str(record_file), "record": record, "model": model}


def main() -> int:
    parser = argparse.ArgumentParser(description="Find described objects in one photo.")
    parser.add_argument("image", help="Path to a JPG or PNG photo")
    parser.add_argument("--prompts", default="chair,towel,hat", help="Comma-separated object descriptions")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--output", default="results", help="Parent folder for unique result folders")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        choices=["yoloe-26n-seg.pt", "yoloe-26s-seg.pt"])
    parser.add_argument("--device", default="cpu", help="cpu, mps (Mac), or 0 (CUDA GPU)")
    parser.add_argument("--image-size", type=int, default=640)
    args = parser.parse_args()
    try:
        run_pipeline(args.image, args.prompts, args.confidence, args.output,
                     args.model, args.device, args.image_size)
    except Exception as error:
        print(f"Could not finish: {error}")
        print("Check the photo and settings. On the first run, internet is needed for model downloads.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
