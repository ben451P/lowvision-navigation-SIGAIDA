"""Compare PyTorch and ONNX NMS-free detections on the same letterboxed image."""

# In another word, checking whether the exported ONNX model produces around the same output as the original PyTorch when given the same input.

from pathlib import Path

from model_config import (
    CHECKPOINT_NAME, CLASSES, ONNX_NAME, VOCAB_NAME, check_ultralytics_version,
    models_parser, require_file, validate_classes,
)


def reference_detections(model, tensor):
    from ultralytics.models.yolo.detect.predict import DetectionPredictor

    # Compare boxes independently of segmentation's empty-mask filtering.
    result = model.predict(tensor, device="cpu", nms=False, conf=0.25,
                           verbose=False, predictor=DetectionPredictor)[0]
    return result.boxes.data.cpu().numpy()


def main(argv=None):
    parser = models_parser(__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--expect-class", choices=CLASSES)
    args = parser.parse_args(argv)
    root = args.models_dir.resolve()
    image_path = require_file(args.image, "comparison image")
    checkpoint = require_file(root / CHECKPOINT_NAME, "checkpoint")
    vocab = require_file(root / VOCAB_NAME, "vocabulary")
    output = require_file(root / ONNX_NAME, "ONNX model")
    check_ultralytics_version()
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from ultralytics import YOLOE
    from ultralytics.data.augment import LetterBox
    from inspect_onnx import validate_contract, validate_manifest

    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    validate_contract(graph)
    validate_manifest(output, output.with_suffix(".manifest.json"))
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot decode image: {image_path}")
    padded = LetterBox(new_shape=(640, 640), auto=False)(image=image)
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    model = YOLOE(str(checkpoint))
    model.load_prompt_embeddings(str(vocab))
    validate_classes(model.names)
    reference = reference_detections(model, torch.from_numpy(tensor))
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    predictions, prototypes = session.run(["output0", "output1"], {"images": tensor})
    if not np.isfinite(predictions).all() or not np.isfinite(prototypes).all():
        raise ValueError("ONNX inference returned non-finite values")
    actual = predictions[0, predictions[0, :, 4] > 0.25, :6].copy()
    actual[:, :4] = np.clip(actual[:, :4], 0, 640)
    if len(reference) == 0:
        raise ValueError("No confident reference detections; choose an image containing a target object")
    if actual.shape != reference.shape:
        raise ValueError(f"Detection count differs: PyTorch={len(reference)}, ONNX={len(actual)}")
    # Both paths return confidence-sorted end-to-end detections; compare each retained row.
    np.testing.assert_array_equal(actual[:, 5], reference[:, 5])
    np.testing.assert_allclose(actual[:, :4], reference[:, :4], atol=0.05, rtol=1e-4)
    np.testing.assert_allclose(actual[:, 4], reference[:, 4], atol=1e-4, rtol=1e-4)
    if args.expect_class and CLASSES.index(args.expect_class) not in actual[:, 5]:
        raise ValueError(f"Expected a confident {args.expect_class} detection")
    print(f"PyTorch/ONNX detection comparison: PASSED ({len(actual)} detections)")
    print("Detected classes:", [CLASSES[int(row[5])] for row in actual])
    print("Mask prototypes are finite; mask reconstruction/accuracy are not tested here.")


if __name__ == "__main__":
    main()
