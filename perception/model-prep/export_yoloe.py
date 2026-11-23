"""Export the configured vocabulary and record hashes of matching artifacts."""

from importlib.metadata import version
import json
from pathlib import Path

from model_config import (
    CHECKPOINT_NAME, CLASSES, EXPORT_SETTINGS, ONNX_NAME, TEXT_PROMPTS, VOCAB_NAME,
    check_ultralytics_version, models_parser, require_file, sha256_file, validate_classes,
)


def write_manifest(output, checkpoint, vocab):
    manifest = output.with_suffix(".manifest.json")
    data = {
        "classes": list(CLASSES),
        "text_prompts": list(TEXT_PROMPTS),
        "export_settings": EXPORT_SETTINGS,
        "versions": {name: version(name) for name in (
            "ultralytics", "onnx", "torch", "torchvision", "numpy", "onnxruntime",
            "opencv-python", "clip",
        )},
        "artifacts": {path.name: sha256_file(path) for path in (output, checkpoint, vocab)},
    }
    manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    args = models_parser(__doc__).parse_args(argv)
    models_dir = args.models_dir.resolve()
    checkpoint = require_file(models_dir / CHECKPOINT_NAME, "checkpoint")
    vocab = require_file(models_dir / VOCAB_NAME, "vocabulary; run prepare_yoloe.py first")
    check_ultralytics_version()
    from ultralytics import YOLOE
    import onnx
    from inspect_onnx import validate_contract

    model = YOLOE(str(checkpoint))
    model.load_prompt_embeddings(str(vocab))
    if model.task != "segment":
        raise ValueError(f"Expected segmentation checkpoint, found {model.task}")
    validate_classes(model.names)
    print("Loaded class mapping:", model.names)
    print("Export settings:", EXPORT_SETTINGS)
    output = Path(model.export(**EXPORT_SETTINGS)).resolve()
    require_file(output, "exported ONNX model")
    if output != models_dir / ONNX_NAME:
        raise RuntimeError(f"ONNX exported to unexpected location: {output}")
    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    validate_contract(graph)
    manifest = write_manifest(output, checkpoint, vocab)
    print("Export successful:", output)
    print("Artifact manifest:", manifest)


if __name__ == "__main__":
    main()
