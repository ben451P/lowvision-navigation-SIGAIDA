# Supplied detector integration — November 30, 2026

## Artifact and installation

User supplied `yoloe-26n-seg.onnx` (11,101,596 bytes) and its export manifest.
SHA-256 matches the manifest:

```text
39c5a5daefd4a301193b7701f38f90c3f0b7f1ff3a07d36009b1af0ba58b051c
```

Original root-level files are preserved. Verified copies are installed in
`perception/models/` and ignored by Git. `python3 -m integration.model_assets <path>`
validates the manifest and installs without overwriting different existing files.
The companion rechecks the hash/settings and compares manifest labels to model
metadata before accepting requests. No separate personalization encoder was supplied.

## Contract

- ONNX IR 8, opset 18; Ultralytics 8.4.189; task segment; end2end True.
- Input `images`: float32 `[1,3,640,640]`, RGB/CHW normalized to [0,1], centered
  letterbox with padding 114. Original-image box coordinates are restored after inference.
- Output `output0`: `[1,300,38]`, xyxy/score/class/32 mask coefficients.
- Output `output1`: `[1,32,160,160]`, mask prototypes. NMS-free; no second NMS.
- Exact ordered labels: person, chair, table, door, towel, backpack, stairs, curb,
  pole, bicycle, car, crosswalk, trash can, traffic cone, elevator.

The C++ validator now returns the loaded vocabulary, accepting only the two known
15/23-class profiles. Decoder class bounds, image app results, worker output and
camera labels respect that profile. No session changes a process-global vocabulary.
The 23-class export preparation defaults remain strict; inspection/parity of the
older export requires the explicit `--allow-legacy` flag.

## Verification

- ONNX checker, shapes/types, metadata, export settings and file hashes passed.
- All 4 CTests passed, including actual C++/Python inference parity on original,
  landscape and portrait images, three repeated inferences per image, real app
  results, annotated image creation and rejection of altered metadata.
- All 21 integration tests passed, including real persistent-worker inference,
  the sample endpoint, manifest tampering, vocabulary-aware unsupported targets,
  authenticated replay, recognition adapter, native spatial/database tests.
- Four model-preparation import/contract checks passed. The full export-training
  suite was attempted but requires torch/Ultralytics packages not installed here;
  no PyTorch checkpoint was supplied, so PyTorch-versus-ONNX parity is not claimed.
- Xcode built and ran BlindNavigator on iPhone 17 Pro Max / iOS 26.0.1. Entered the
  local companion token and used **Test real model on sample photo**. The running
  app visibly displayed: `Sample photo: person detected ahead, distance unavailable.`

Runtime packages: C++ OpenCV 5.0.0 / ONNX Runtime 1.30.0; Python reference OpenCV
5.0.0 / ONNX Runtime 1.32.0 / ONNX 1.23.2. These are the tested Mac versions, not
the original Windows export environment listed in the supplied manifest.

### Preprocessing discrepancy resolved

Standard OpenCV INTER_LINEAR resize differed by one uint8 level between the native
Homebrew and Python wheel builds (maximum normalized difference ~0.00392163), even
with the same OpenCV version. Both comparison and runtime now use INTER_LINEAR_EXACT,
which preserves bilinear resizing while making rounding deterministic. Padding,
color order, normalization, dimensions and coordinate reversal are unchanged.
Maximum C++/Python tensor difference is now 5.96046e-08, within the original 1e-7
threshold; detection tolerances remain 2e-4 confidence and 0.2 pixels. No tolerances
were loosened. The Python reference implements the pinned static letterbox geometry
without importing the training stack.

The sample originally yielded person score 0.857499 with standard native resizing.
Deterministic resizing yields 0.865525 and xywh approximately
`[192.292,22.5903,854.317,984.666]`. This small score shift is recorded rather than
claiming byte-identical compatibility with the older resize implementation.
The model's weights and tensor contract were not modified.

## Reproduce

```bash
python3 -m integration.model_assets yoloe-26n-seg.onnx
.venv-integration/bin/python perception/model-prep/inspect_onnx.py --allow-legacy
cmake -S perception -B perception/build -DCMAKE_BUILD_TYPE=Release \
  -DSIGAIDA_TEST_PYTHON="$PWD/.venv-integration/bin/python" \
  -DSIGAIDA_TEST_ALLOW_LEGACY=ON
cmake --build perception/build -j 4
ctest --test-dir perception/build --output-on-failure
.venv-integration/bin/python -m unittest discover -s integration/tests -v
python3 -m integration.demo --model perception/models/yoloe-26n-seg.onnx \
  --image perception/assets/original.png --target person
```

Reference-test dependencies are numpy, pillow, onnx, onnxruntime and
opencv-python==5.0.0.93 in `.venv-integration`. The companion itself still uses
standard-library Python plus the built native libraries for category detection.

Remaining validation: physical-phone camera/depth alignment, end-to-end latency,
VoiceOver/haptics, and accuracy on held-out household scenes. Sample-image success
is not a navigation-safety or all-class accuracy evaluation. Water bottles, keys,
wallets and the other newer classes require the 23-class model. Personal ownership
matching requires its separate encoder and enrollment data.
