"""Compare the C++ pipeline with Python ONNX Runtime on the real SIGAIDA export."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def run(command):
    result = subprocess.run([str(arg) for arg in command], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Command failed: {command}\n{result.stdout}\n{result.stderr}")
    print(result.stdout.strip())
    # vcpkg duplicate-schema diagnostics can be large. Include stderr on failure
    # and summarize its presence on success.
    if result.stderr:
        print("Process emitted diagnostics on stderr (exit status 0).")
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--camera", required=True, type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--allow-legacy", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "model-prep"))
    from inspect_onnx import validate_contract, validate_manifest
    from model_config import CLASSES, ONNX_NAME
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort

    model = (args.models_dir or root / "models") / ONNX_NAME
    graph = onnx.load(str(model))
    onnx.checker.check_model(graph)
    validate_contract(graph, allow_legacy=args.allow_legacy)
    validate_manifest(model, model.with_suffix(".manifest.json"), allow_legacy=args.allow_legacy)
    CLASSES = json.loads(model.with_suffix(".manifest.json").read_text())["classes"]
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    image = cv2.imread(str(root / "assets" / "original.png"))
    if image is None:
        raise ValueError("Cannot decode original.png")
    with tempfile.TemporaryDirectory(prefix="sigaida-cpp-") as folder:
        folder = Path(folder)
        # Real image plus asymmetric resize/padding cases, including a .5 resize tie.
        for name, source in [("original", image),
                             ("landscape", cv2.resize(image, (1280, 641))),
                             ("portrait", cv2.resize(image, (641, 1280)))]:
            image_path = folder / f"{name}.png"
            cv2.imwrite(str(image_path), source)
            # Reproduce the pinned static LetterBox contract without loading torch.
            h, w = source.shape[:2]
            gain = min(640 / w, 640 / h)
            rw, rh = max(round(w * gain), 1), max(round(h * gain), 1)
            left, top = (640 - rw) // 2, (640 - rh) // 2
            padded = cv2.copyMakeBorder(cv2.resize(source, (rw, rh), interpolation=cv2.INTER_LINEAR_EXACT), top, 640-rh-top,
                                        left, 640-rw-left, cv2.BORDER_CONSTANT, value=(114,114,114))
            tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None],
                                          dtype=np.float32) / 255
            predictions, prototypes = session.run(None, {"images": tensor})
            if not np.isfinite(predictions).all() or not np.isfinite(prototypes).all():
                raise ValueError("Non-finite Python inference output")
            rows = predictions[0, predictions[0, :, 4] > 0.25, :6].copy()
            if name == "original" and not np.any(rows[:, 5] == CLASSES.index("person")):
                raise ValueError("Expected a person in original.png")
            height, width = source.shape[:2]
            scale = min(640 / width, 640 / height)
            left = round((640 - max(round(width * scale), 1)) / 2 - 0.1)
            top = round((640 - max(round(height * scale), 1)) / 2 - 0.1)
            rows[:, [0, 2]] = np.clip((rows[:, [0, 2]] - left) / scale, 0, width)
            rows[:, [1, 3]] = np.clip((rows[:, [1, 3]] - top) / scale, 0, height)
            rows[:, 2:4] -= rows[:, :2]
            rows = rows[(rows[:, 2] > 0) & (rows[:, 3] > 0)]
            if name == "original":
                original_classes = {int(value) for value in rows[:, 5]}
            tensor_path, rows_path = folder / "tensor.bin", folder / "rows.bin"
            tensor.tofile(tensor_path)
            rows.astype(np.float32).tofile(rows_path)
            print(name)
            run([args.runner, model, image_path, tensor_path, rows_path])

        output = folder / "detections.png"
        run([args.cli, model, root / "assets" / "original.png", output])
        annotated = cv2.imread(str(output))
        if annotated is None or annotated.shape != image.shape or np.array_equal(annotated, image):
            raise ValueError("CLI did not save an annotated image at the original dimensions")

        # Exercise real inference -> adapter -> app fields, not synthetic detections.
        missing = next(label for index, label in enumerate(CLASSES)
                       if index not in original_classes)
        for target, status, message in [
            ("person", "found", "Person detected in the current image."),
            (" \tPeRsOn ", "found", "Person detected in the current image."),
            (missing, "searching", f"Searching for {missing}."),
            ("toaster", "unavailable", "Target is not supported by the current model."),
            (" \t", "invalidFrame", "Enter a target object."),
        ]:
            # Remove the previous output so a stale image cannot satisfy this check.
            output.unlink()
            result = run([args.cli, model, root / "assets" / "original.png", output, target])
            expected = ["App result:", f"  status: {status}",
                        f"  message: {message}", "  distanceMeters: -1"]
            if result.stdout.splitlines()[-4:] != expected:
                raise ValueError(f"Wrong app fields for target {target!r}: {result.stdout}")
            annotated = cv2.imread(str(output))
            if (annotated is None or annotated.shape != image.shape
                    or np.array_equal(annotated, image)):
                raise ValueError("Target mode did not save an annotated original-size image")
        print("Real-image app result fields: PASSED")

        # Same tensor layout, stale labels or wrong export semantics must be rejected.
        for key, value in [("names", "{0: 'wrong label'}"), ("end2end", "False"),
                           ("task", "detect")]:
            changed = onnx.ModelProto()
            changed.CopyFrom(graph)
            for item in changed.metadata_props:
                if item.key == key:
                    item.value = value
            invalid = folder / f"invalid-{key}.onnx"
            onnx.save(changed, str(invalid))
            result = subprocess.run([str(args.cli), str(invalid),
                                     str(root / "assets" / "original.png"), str(output)],
                                    capture_output=True, text=True)
            if result.returncode == 0 or f"Unexpected YOLOE metadata: {key}" not in result.stderr:
                raise ValueError(f"CLI did not reject invalid {key} metadata")
            result = subprocess.run([str(args.camera), "--live", str(invalid)],
                                    capture_output=True, text=True, timeout=30)
            if result.returncode == 0 or f"Unexpected YOLOE metadata: {key}" not in result.stderr:
                raise ValueError(f"Camera mode did not reject invalid {key} metadata before capture")
        print("CLI image output and incompatible-model rejection: PASSED")


if __name__ == "__main__":
    main()
