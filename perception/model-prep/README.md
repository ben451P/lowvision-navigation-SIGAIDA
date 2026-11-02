# YOLOE-26n model preparation

These developer tools prepare a fixed-vocabulary segmentation model for SIGAIDA.
The C++ detector consumes the resulting fixed-contract export for box detection.

## Configuration and environment

`model_config.py` is the single source of truth for the ordered vocabulary,
artifact names, Ultralytics version, and export settings. The 15 class IDs are:

0. person
1. chair
2. table
3. door
4. towel
5. backpack
6. stairs
7. curb
8. pole
9. bicycle
10. car
11. crosswalk
12. trash can
13. traffic cone
14. elevator

The first six IDs preserve the original mapping. Existing six-class embeddings
and ONNX files must be regenerated; export and inspection deliberately reject
them. Changing a label or its order also requires regeneration.

Run commands in this guide from `perception/model-prep/`.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Linux (Bash)

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install Python 3.14 and its venv support first if unavailable. Linux installation
and inference have not been verified here; wheel availability for the pinned
packages depends on your platform. The commands keep the same pinned versions.

The requirements pin the tested Windows CPU environment (Python 3.14), including
Ultralytics 8.4.189, PyTorch, ONNX, ONNX Runtime, and a pinned CLIP tokenizer
commit (installing it requires Git). This is not a complete
transitive dependency lock or a promise of bit-identical exports. Scripts reject
other Ultralytics versions because prediction/export behavior is version-specific.

## Prepare, export, and inspect

Place a trusted `yoloe-26n-seg.pt` checkpoint in `perception/models/`.
Preparation also needs `mobileclip2_b.ts`; Ultralytics may download the encoder
and its tokenizer dependency if they are unavailable. Model files execute
third-party loading code, so use trusted sources.

### Windows (PowerShell)

```powershell
python .\prepare_yoloe.py
python .\export_yoloe.py
python .\inspect_onnx.py
```

### Linux (Bash)

```bash
python ./prepare_yoloe.py
python ./export_yoloe.py
python ./inspect_onnx.py
```

Preparation saves `sigaida_vocab.npz`. Export restores those embeddings, checks
the ordered labels and segmentation task, and uses these explicit settings:

- ONNX opset 18, CPU, FP32 (`quantize=None`).
- Input 640 x 640, batch 1, static dimensions.
- `nms=False`: the YOLO26 end-to-end, NMS-free prediction path.
- `simplify=False`.

Export writes `yoloe-26n-seg.onnx` and
`yoloe-26n-seg.manifest.json`. The manifest records class order, settings,
dependency versions, and SHA-256 hashes of the checkpoint, vocabulary, and ONNX.
It identifies corresponding artifacts; it is not a publisher signature.

Inspection runs the ONNX graph checker and enforces the input/output signature,
opset/IR, task, exporter version, class mapping, and static NMS-free metadata.
It verifies the ONNX hash and the checkpoint/vocabulary hashes when those files
are present. Ordinary deployment needs only ONNX and its manifest.

Each command supports `--models-dir PATH` to use a separate artifact directory.
The directory must contain the checkpoint, and preparation requires the encoder
there if it must run offline. Commands overwrite their generated artifacts.
Imports perform no model loading, downloads, inference, or export.

## Tensor and image contract

The contract checked by `inspect_onnx.py` is:

- ONNX IR 8, default-domain opset 18.
- Input `images`: FP32 `[1, 3, 640, 640]`.
- Output `output0`: FP32 `[1, 300, 38]`.
- Output `output1`: FP32 `[1, 32, 160, 160]`.
- Segmentation task, end-to-end output, and the 15 configured labels.

Preprocess an OpenCV BGR image as follows:

1. Letterbox to 640 x 640 while preserving aspect ratio. Use scale
   `r = min(640 / width, 640 / height)`, rounded resized dimensions, linear
   interpolation, and centered constant padding with BGR value `(114,114,114)`.
   Disable automatic stride-dependent rectangle sizing (`auto=False`).
2. Convert BGR to RGB.
3. Convert HWC to contiguous NCHW with batch 1, FP32, and divide by 255.

Each `output0` row contains
`[x1, y1, x2, y2, confidence, class_id, 32 mask coefficients]`.
Boxes use pixel coordinates in the padded 640 x 640 input; the class ID is an
integer encoded as FP32. Confidence is the selected class score; do not multiply
it by a separate objectness value. The last dimension 38 is six detection fields plus
32 coefficients, and does not grow with the vocabulary size.

Apply confidence filtering (the comparison command uses 0.25). Do not apply
additional NMS to this NMS-free output. For original-image boxes, subtract the
actual left/top padding, divide coordinates by `r`, and clip to image bounds.
Ultralytics computes left/top with `round(half_padding - 0.1)`; use the same
rounded resize and padding values for reversal, especially on odd dimensions.

`output1` contains mask prototypes. Reconstruct masks from the corresponding
coefficients and prototypes, crop to the detection box, and reverse letterbox
padding/resizing consistently. Mask reconstruction and mask accuracy are not
validated by these tools.

## Inference comparison and regression checks

After preparation and export, run the supplied non-square image containing a
person through PyTorch and ONNX Runtime:

### Windows (PowerShell)

```powershell
python .\compare_inference.py ..\assets\original.png --expect-class person
python -B -m unittest discover -s . -p test_model_prep.py -v
```

### Linux (Bash)

```bash
python ./compare_inference.py ../assets/original.png --expect-class person
python -B -m unittest discover -s . -p test_model_prep.py -v
```

The comparison sends the same letterboxed RGB tensor to both runtimes, selects
the NMS-free PyTorch path, and checks all detections above confidence 0.25 for
equal count/classes, boxes (0.05 pixel absolute tolerance plus 1e-4 relative),
and scores (1e-4 absolute/relative tolerance). Empty reference detections fail.
The reference uses the detection predictor so empty segmentation masks do not
remove otherwise valid detections from only one side of the comparison.
`--expect-class` optionally requires a known visible target. Both ONNX outputs
must be finite. This tests export parity on one image, not general detection
accuracy, all 15 classes, mask reconstruction, or C++ integration.

Regression tests use temporary files and small synthetic ONNX graphs to check
stale vocabularies, invalid contracts, replaced artifacts, import safety, and
missing-file checks under optimized Python. They do not load the real checkpoint.

## C++ integration and artifact management

The C++ detector now implements this letterbox preprocessing and two-output
NMS-free contract for boxes. It checks the ordered vocabulary against its class
labels and restores boxes to original-image coordinates. Mask reconstruction
is not implemented. See the [C++ guide](../README.md) for CLI commands and the
optional C++/Python parity test. Run `inspect_onnx.py` before deployment to verify
artifact hashes; the C++ runtime checks shapes and metadata but not file hashes.

Generated `.pt`, `.npz`, `.ts`, `.onnx`, and `.manifest.json` model artifacts
are ignored by Git. Share matching binaries and the manifest through the team's
artifact storage, or adopt Git LFS explicitly. Commit the scripts, requirements,
tests, and documentation.
