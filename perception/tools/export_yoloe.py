"""Create the exact YOLOE export understood by the C++ detector.

Text descriptions are encoded in Python at export time. C++ then runs offline
with the selected categories. This does not train a model or learn new weights.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototype"))
from pipeline import DEFAULT_MODEL, parse_prompts

CONTRACT_VERSION = "sigaida-yoloe26-raw-seg-v1"
ULTRALYTICS_VERSION = "8.4.183"


def export_model(prompts, destination, model_name=DEFAULT_MODEL, image_size=640):
    import onnx
    import onnxruntime as ort
    from ultralytics import YOLOE

    labels = parse_prompts(prompts)
    if len(labels) > 512:
        raise ValueError("Use at most 512 object descriptions for this prototype.")
    if not 32 <= image_size <= 2048 or image_size % 32:
        raise ValueError("Image size must be a multiple of 32 between 32 and 2048.")
    if version("ultralytics") != ULTRALYTICS_VERSION:
        raise RuntimeError("Install tools/requirements-export.txt to use the tested exporter version.")
    destination = Path(destination).expanduser().resolve()
    if destination.suffix.lower() != ".onnx":
        raise ValueError("The exported filename must end in .onnx.")
    if destination == Path(model_name).expanduser().resolve():
        raise ValueError("Output must differ from the source checkpoint.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    model = YOLOE(model_name)
    model.set_classes(labels)
    contract = {
        "version": CONTRACT_VERSION,
        "ultralytics_version": ULTRALYTICS_VERSION,
        "source_checkpoint": Path(model_name).name,
        "labels": labels,
        "image_size": image_size,
        "mask_channels": 32,
        "input_name": "images",
        "output_name": "output0",
        "layout": "BCN_xywh_scores_masks",
        "preprocess": "letterbox_rgb_chw_float01",
    }
    # Stage export beside the destination, then atomically replace the completed file.
    with tempfile.TemporaryDirectory(prefix="yoloe-export-", dir=destination.parent) as temp:
        model.model.pt_path = str(Path(temp) / "prompted.pt")
        exported = Path(model.export(format="onnx", imgsz=image_size, batch=1,
                                     dynamic=False, nms=None, opset=17, simplify=False,
                                     device="cpu"))
        graph = onnx.load(str(exported))
        metadata = {entry.key: entry.value for entry in graph.metadata_props}
        metadata["sigaida_contract"] = json.dumps(contract, ensure_ascii=False)
        onnx.helper.set_model_props(graph, metadata)
        onnx.checker.check_model(graph)
        onnx.save(graph, str(exported))
        session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
        inputs, outputs = session.get_inputs(), session.get_outputs()
        candidates = sum((image_size // stride) ** 2 for stride in (8, 16, 32))
        if (len(inputs) != 1 or inputs[0].name != "images" or
                inputs[0].type != "tensor(float)" or inputs[0].shape != [1, 3, image_size, image_size] or
                len(outputs) != 2 or outputs[0].name != "output0" or
                outputs[0].type != "tensor(float)" or
                outputs[0].shape != [1, 4 + len(labels) + 32, candidates] or
                outputs[1].name != "output1" or outputs[1].type != "tensor(float)" or
                outputs[1].shape != [1, 32, image_size // 4, image_size // 4] or
                metadata.get("end2end") != "False"):
            raise RuntimeError("Exporter produced an unsupported model contract; no file was published.")
        del session
        exported.replace(destination)
    print(f"Exported {destination}\nConfigured objects: {', '.join(labels)}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, help='For example: "chair,towel,hat"')
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        choices=["yoloe-26n-seg.pt", "yoloe-26s-seg.pt"])
    parser.add_argument("--image-size", type=int, default=640)
    args = parser.parse_args()
    try:
        export_model(args.prompts, args.output, args.model, args.image_size)
    except Exception as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
