"""Validate ONNX structure, the SIGAIDA tensor contract, and export provenance."""

import ast
import json
from pathlib import Path

from model_config import (
    CHECKPOINT_NAME, CLASSES, EXPORT_SETTINGS, ONNX_NAME, TEXT_PROMPTS, ULTRALYTICS_VERSION,
    VOCAB_NAME, models_parser,
    require_file, sha256_file, validate_classes,
)


def tensor_signature(tensor):
    tensor_type = tensor.type.tensor_type
    shape = [dim.dim_value if dim.HasField("dim_value") else dim.dim_param or "?"
             for dim in tensor_type.shape.dim]
    return tensor.name, tensor_type.elem_type, shape


def validate_contract(model, allow_legacy=False):
    # ONNX TensorProto.FLOAT = 1; no third-party imports during module initialization.
    expected_inputs = [("images", 1, [1, 3, 640, 640])]
    expected_outputs = [("output0", 1, [1, 300, 38]), ("output1", 1, [1, 32, 160, 160])]
    if [tensor_signature(t) for t in model.graph.input] != expected_inputs:
        raise ValueError("Unexpected ONNX input contract; expected FP32 images [1, 3, 640, 640]")
    if [tensor_signature(t) for t in model.graph.output] != expected_outputs:
        raise ValueError("Unexpected ONNX output contract; expected NMS-free segmentation outputs")
    if model.ir_version != 8 or [(o.domain, o.version) for o in model.opset_import] != [("", 18)]:
        raise ValueError("Expected ONNX IR 8 and default-domain opset 18")
    metadata = {item.key: item.value for item in model.metadata_props}
    if metadata.get("task") != "segment" or metadata.get("version") != ULTRALYTICS_VERSION:
        raise ValueError("Unexpected ONNX task or Ultralytics version metadata")
    if metadata.get("end2end") != "True":
        raise ValueError("Expected end2end=True ONNX metadata")
    try:
        names = ast.literal_eval(metadata.get("names", "None"))
        args = ast.literal_eval(metadata.get("args", "None"))
    except (SyntaxError, ValueError) as error:
        raise ValueError("Invalid ONNX class/export metadata") from error
    if not isinstance(names, (list, dict)) or not isinstance(args, dict):
        raise ValueError("Missing ONNX class/export metadata")
    validate_classes(names, allow_legacy=allow_legacy)
    if args.get("nms") is not False or args.get("dynamic") is not False or args.get("batch") != 1:
        raise ValueError("Expected static, batch-one, nms=False ONNX export metadata")


def validate_manifest(output, manifest, allow_legacy=False):
    data = json.loads(require_file(manifest, "artifact manifest; rerun export").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Artifact manifest must be a JSON object")
    legacy = allow_legacy and data.get("classes") == list(CLASSES[:15])
    if (data.get("classes") != list(CLASSES) and not legacy) or data.get("export_settings") != EXPORT_SETTINGS:
        raise ValueError("Artifact manifest differs from the configured vocabulary/export settings")
    if not legacy and data.get("text_prompts") != list(TEXT_PROMPTS):
        raise ValueError("Artifact manifest differs from the configured text prompts")
    versions = data.get("versions")
    if not isinstance(versions, dict) or versions.get("ultralytics") != ULTRALYTICS_VERSION:
        raise ValueError("Artifact manifest has missing or unexpected exporter version")
    artifacts = data.get("artifacts", {})
    if not isinstance(artifacts, dict) or set(artifacts) != {output.name, CHECKPOINT_NAME, "sigaida_vocab.npz" if legacy else VOCAB_NAME}:
        raise ValueError("Artifact manifest must include ONNX, checkpoint, and vocabulary hashes")
    for name, expected in artifacts.items():
        if not isinstance(expected, str) or len(expected) != 64 or any(
            char not in "0123456789abcdef" for char in expected
        ):
            raise ValueError(f"Invalid SHA-256 hash in manifest: {name}")
        if name != Path(name).name:
            raise ValueError("Invalid artifact filename in manifest")
        path = output.parent / name
        # Deployment needs only ONNX + manifest; validate source hashes when present.
        if (path == output or path.exists()) and sha256_file(path) != expected:
            raise ValueError(f"Artifact hash mismatch: {path}")


def main(argv=None):
    parser = models_parser(__doc__)
    parser.add_argument("--allow-legacy", action="store_true", help="Accept the known 15-class export")
    args = parser.parse_args(argv)
    output = require_file(args.models_dir.resolve() / ONNX_NAME, "ONNX model")
    import onnx
    from onnx import TensorProto

    model = onnx.load(str(output))
    onnx.checker.check_model(model)
    validate_contract(model, allow_legacy=args.allow_legacy)
    validate_manifest(output, output.with_suffix(".manifest.json"), allow_legacy=args.allow_legacy)
    print("ONNX structure, SIGAIDA contract, and artifact hashes: PASSED")
    print("ONNX IR:", model.ir_version, "opset:", EXPORT_SETTINGS["opset"])
    for label, tensors in (("INPUTS", model.graph.input), ("OUTPUTS", model.graph.output)):
        print(label)
        for tensor in tensors:
            name, dtype, shape = tensor_signature(tensor)
            print(f"  {name}: {shape} {TensorProto.DataType.Name(dtype)}")
    print("METADATA")
    for item in model.metadata_props:
        print(f"  {item.key}: {item.value}")


if __name__ == "__main__":
    main()
