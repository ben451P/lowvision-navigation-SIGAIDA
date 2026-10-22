"""Photo + descriptions -> configured ONNX model -> native C++ detections."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from export_yoloe import CONTRACT_VERSION, ULTRALYTICS_VERSION, export_model
from pipeline import DEFAULT_MODEL, parse_prompts, validate_settings


def main():
    folder = Path(__file__).resolve().parents[1]
    binary = folder / "build" / ("detect_image.exe" if sys.platform == "win32" else "detect_image")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--prompts", default="chair,towel,hat")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--binary", type=Path, default=binary)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        labels = parse_prompts(args.prompts)
        validate_settings(args.confidence, 640)
        photo = Path(args.image).expanduser().resolve()
        if not args.binary.is_file():
            raise FileNotFoundError(f"Build the C++ project first. Executable not found: {args.binary}")
        import cv2
        if not photo.is_file() or cv2.imread(str(photo)) is None:
            raise ValueError("Choose a readable JPG or PNG photo.")
        args.output.mkdir(parents=True, exist_ok=True)
        cache = args.output / ".model-cache"
        cache.mkdir(exist_ok=True)
        key = json.dumps([CONTRACT_VERSION, ULTRALYTICS_VERSION, DEFAULT_MODEL, labels, 640])
        model = cache / (hashlib.sha256(key.encode()).hexdigest() + ".onnx")
        if not model.exists():
            export_model(labels, model)
        prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
        run = Path(tempfile.mkdtemp(prefix=prefix, dir=args.output))
        subprocess.run([str(args.binary.resolve()), str(model.resolve()), str(photo),
                        str(run / "annotated.jpg"), "--confidence", str(args.confidence),
                        "--json", str(run / "detections.json")], check=True)
        result = json.loads((run / "detections.json").read_text())
        if result["prompts"] != labels:
            raise RuntimeError("Cached model labels differ from the requested objects; remove the cached ONNX file.")
        result["input_sha256"] = hashlib.sha256(photo.read_bytes()).hexdigest()
        result["model_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
        (run / "detections.json").write_text(json.dumps(result, indent=2) + "\n")
        (run / "review.md").write_text(
            "# C++ object detection experiment\n\n"
            f"Objects: {', '.join(labels)}\n\nConfidence: {args.confidence}\n\n"
            "![Result](annotated.jpg)\n\n"
            "- Correct detections:\n- Wrong labels or boxes:\n- Missed objects:\n"
            "- Lighting, blur or occlusion:\n\n"
            "Python configures/caches the model; C++ runs image inference and draws boxes.\n"
            "Changing descriptions creates another export. This does not train new weights.\n")
        print(f"Experiment saved: {run.resolve()}")
    except Exception as error:
        print(f"Pipeline failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
