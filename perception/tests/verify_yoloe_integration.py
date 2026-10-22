"""Compare the native executable with the real Python model on the same photos.

Requires tools/requirements-export.txt and an exported model from export_yoloe.py.
Uses explicit checks (not assert) so validation remains enabled under python -O.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
import onnxruntime as ort
import onnx
import torch
from ultralytics import YOLOE
from ultralytics.data.augment import LetterBox
from ultralytics.utils import nms, ops


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--checkpoint", default="yoloe-26n-seg.pt")
    parser.add_argument("--image", required=True, nargs="+", type=Path)
    parser.add_argument("--confidence", default=0.25, type=float)
    parser.add_argument("--require-label", help="Require this correct label in the first image")
    args = parser.parse_args()
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    contract = json.loads(session.get_modelmeta().custom_metadata_map["sigaida_contract"])
    model = YOLOE(args.checkpoint)
    model.set_classes(contract["labels"])
    with tempfile.TemporaryDirectory(prefix="verify-yoloe-") as temp:
        temp = Path(temp)
        blank = temp / "blank.png"
        cv2.imwrite(str(blank), np.zeros((321, 517, 3), dtype=np.uint8))
        first = cv2.imread(str(args.image[0]))
        require(first is not None, "Cannot read the first fixture image")
        odd, portrait = temp / "odd-resized.png", temp / "portrait-crop.png"
        cv2.imwrite(str(odd), cv2.resize(first, (911, 681)))
        margin = first.shape[1] // 5
        cv2.imwrite(str(portrait), first[:, margin:first.shape[1] - margin])
        images = args.image + [odd, portrait, blank]
        for index, photo in enumerate(images):
            original = cv2.imread(str(photo))
            require(original is not None, f"Cannot read {photo}")
            result_path, annotated = temp / f"{index}.json", temp / f"{index}.jpg"
            process = subprocess.run([str(args.binary.resolve()), str(args.model.resolve()),
                                      str(photo.resolve()), str(annotated), "--json", str(result_path),
                                      "--confidence", str(args.confidence)], capture_output=True, text=True)
            require(process.returncode == 0, process.stderr[-3000:])
            actual = json.loads(result_path.read_text())
            require(actual["prompts"] == contract["labels"], "Label order changed in C++")
            require(cv2.imread(str(annotated)).shape == original.shape, "Output image size changed")
            # Different OpenCV builds can round resized uint8 pixels differently.
            fixture = temp / "input.f32"
            fixture_binary = args.binary.with_name("verify_yoloe_decode" + args.binary.suffix)
            process = subprocess.run([str(fixture_binary.resolve()), str(photo.resolve()),
                                      str(fixture), str(contract["image_size"])],
                                     capture_output=True, text=True)
            require(process.returncode == 0, process.stderr[-3000:])
            size = contract["image_size"]
            native_input = np.fromfile(fixture, dtype=np.float32).reshape(1, 3, size, size)
            padded = LetterBox((size, size), auto=False)(image=original)
            python_input = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
            pixel_error = float(np.max(np.abs(native_input - python_input)))
            require(pixel_error <= 1 / 255 + 1e-6, f"Preprocessing differs by >1 pixel level: {pixel_error}")
            raw = session.run(["output0"], {"images": native_input})[0]
            same_input = nms.non_max_suppression(torch.from_numpy(raw), conf_thres=args.confidence,
                                                 iou_thres=0.7, nc=len(contract["labels"]))[0]
            same_input[:, :4] = ops.scale_boxes((size, size), same_input[:, :4], original.shape)
            expected = model.predict(torch.from_numpy(native_input), conf=args.confidence, iou=0.7,
                                     imgsz=size, rect=False, device="cpu", verbose=False)[0]
            expected_rows = expected.boxes.data.clone()
            expected_rows[:, :4] = ops.scale_boxes((size, size), expected_rows[:, :4], original.shape)
            # Compare both inference engines with identical pixels. Input resizing is
            # checked separately above because OpenCV builds differ by one uint8 level.
            for reference, rows, score_limit, box_limit in [
                ("same tensor ONNX", same_input[:, :6].cpu().numpy(), 0.0001, 1.01),
                ("same tensor PyTorch", expected_rows.cpu().numpy(), 0.0001, 1.01),
            ]:
                require(len(rows) == len(actual["detections"]), f"{reference}: detection count differs")
                remaining = list(actual["detections"])
                max_box_error, max_score_error = 0.0, 0.0
                for row in rows:
                    xyxy, score, cls = row[:4], float(row[4]), int(row[5])
                    matches = [(i, float(np.max(np.abs(np.array(d["box_xyxy"]) - xyxy))))
                               for i, d in enumerate(remaining) if d["class_id"] == cls]
                    require(bool(matches), f"{reference}: missing class {cls} in C++")
                    chosen, error = min(matches, key=lambda item: item[1])
                    detection = remaining.pop(chosen)
                    score_error = abs(detection["confidence"] - score)
                    require(error <= box_limit, f"{reference}: box mismatch {error} pixels")
                    require(score_error <= score_limit, f"{reference}: score mismatch {score_error}")
                    max_box_error = max(max_box_error, error)
                    max_score_error = max(max_score_error, score_error)
                print(f"PASS {photo.name} / {reference}: {len(rows)} detections; "
                      f"max box difference {max_box_error:.4f}px; score difference {max_score_error:.7f}")
            if index == 0 and args.require_label:
                require(any(d["label"] == args.require_label for d in actual["detections"]),
                        f"Expected {args.require_label} in first test photo")
            if photo == blank:
                require(actual["detection_count"] == 0, "Unexpected detection on blank image")
        for flags in [["--confidence", "nan"], ["--confidence", "0"], ["--unknown", "1"]]:
            process = subprocess.run([str(args.binary.resolve()), str(args.model.resolve()),
                                      str(args.image[0].resolve()), str(temp / "invalid.jpg"), *flags],
                                     capture_output=True, text=True)
            require(process.returncode != 0, f"Invalid options accepted: {flags}")
        print("PASS invalid CLI options rejected")
        graph = onnx.load(str(args.model))
        for marker in ("unsupported-version", None):
            metadata = {item.key: item.value for item in graph.metadata_props}
            if marker is None:
                metadata.pop("sigaida_contract", None)
            else:
                invalid = dict(contract, version=marker)
                metadata["sigaida_contract"] = json.dumps(invalid)
            onnx.helper.set_model_props(graph, metadata)
            bad_model = temp / "unsupported.onnx"
            onnx.save(graph, str(bad_model))
            process = subprocess.run([str(args.binary.resolve()), str(bad_model),
                                      str(args.image[0].resolve()), str(temp / "invalid.jpg")],
                                     capture_output=True, text=True)
            require(process.returncode != 0, f"Unsupported export accepted: {marker}")
        print("PASS incompatible and untagged YOLOE models rejected")


if __name__ == "__main__":
    main()
