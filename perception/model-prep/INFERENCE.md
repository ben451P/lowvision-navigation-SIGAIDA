# Parts 3 and 4: run the team's ONNX export

**Current status (October 27, 2026):** Python inference, permanent reference saving,
and the C++ reader are implemented. Checks passed on a locally reproduced model
using Ultralytics 8.4.189 and the documented six classes. The separately shared
teammate ONNX file has not been received or tested. Its final validation remains pending.

The earlier raw-output prototype is documented separately in
[the raw pipeline guide](../docs/RAW_PIPELINE.md).

## What the output means

Each of the 300 rows in `output0` contains:

```text
left, top, right, bottom, confidence, class_id, 32 mask coefficients
```

The box coordinates refer to the padded 640×640 input. The last 32 numbers are
segmentation data, not additional object categories. We currently return boxes
only. `output1` contains mask prototypes and is not needed for the C++ box output.

Classes must stay in this order: person, chair, table, door, towel, backpack.
The runner verifies that mapping from the model's metadata before inference.
It rejects other mappings instead of guessing labels from the tensor size.

The teammate's `nms=False` is correct for this NMS-free export. The model already
selects up to 300 rows. Apply confidence filtering and restore coordinates; do not
run additional NMS or treat its xyxy boxes as center/width/height. The earlier
raw-output parser remains available for its different, tagged export.

## 1. Obtain the model

Put the teammate's file at `perception/models/yoloe-26n-seg.onnx`. Do not overwrite
it with an older model just because the filenames match. The runner saves a SHA-256
fingerprint so reference results can be tied to the exact file.

The documented model uses opset 18, FP32, fixed batch 1, input `images`
`[1,3,640,640]`, outputs `output0` `[1,300,38]` and `output1` `[1,32,160,160]`.
Metadata must say `version=8.4.189`, `task=segment`, `end2end=True` and list the six
classes. Python verifies the graph, opset, metadata, shapes and data types.
C++ checks metadata, tensor names, shapes and types before processing outputs.

## 2. Part 3 — Python inference and saved references

From the repository root, create a Python environment and install:

```sh
python -m pip install -r perception/tools/requirements-inference.txt
python perception/tools/onnx_reference.py --model perception/models/yoloe-26n-seg.onnx --images perception/assets/original.png --output results/onnx-references
```

Replace the image path with your photo, or list several photos after `--images`.
The default confidence cutoff is 0.25; change it with `--confidence 0.10` for an
experiment with more guesses. Lower thresholds may include more wrong objects.
This runner uses ONNX Runtime directly; it needs neither PyTorch nor the `.pt`,
`.npz` or MobileCLIP files and does not re-export the model.

Every run creates a new folder. For each photo it keeps:

- `original.png`, `letterboxed.png`, `annotated.jpg`: decoded input, padded input and labeled result.
- `input.npy`: exact RGB, normalized, float32 input tensor.
- `output0.npy`: all 300 raw rows before confidence filtering.
- `detections.json`: original-image boxes, scores, class names, input/model hashes and runtime versions.
- `model.json`: inspected model specification and original metadata.
- `review.md`: record what was correct, incorrect or missing after viewing the photo.

The mask prototype shape is recorded; prototype arrays are not retained because
this task uses boxes only. References remain saved after the program exits.

## 3. Part 4 — C++ inference

Build using the [main README](../README.md#2-build). The manifest now includes
nlohmann-json as well as OpenCV and ONNX Runtime. On macOS/Linux:

```sh
cmake --build perception/build
./perception/build/detect_image perception/models/yoloe-26n-seg.onnx perception/assets/original.png results/cpp/annotated.jpg --json results/cpp/detections.json --confidence 0.25
```

On Windows use `perception\build\detect_image.exe` after a Ninja build.
The executable automatically recognizes the teammate's metadata and output shapes.
It letterboxes the image, converts BGR to RGB, normalizes to `[0,1]`, runs ONNX
Runtime, filters rows, restores boxes and saves names, scores and coordinates.
C++ rounds left/top down and right/bottom up to whole pixels. `--iou` is rejected
for this NMS-free model because no extra NMS is applied.

Once built, C++ runs the shared ONNX file without Python or internet.

## 4. Compare Python and C++ and keep the evidence

Build with tests enabled (the default), then run:

```sh
ctest --test-dir perception/build --output-on-failure
python -m unittest discover -s perception/tests -p 'test_onnx_reference.py' -v
python perception/tests/verify_e2e_integration.py --model perception/models/yoloe-26n-seg.onnx --binary perception/build/detect_image --images perception/assets/original.png --require-label person --output results/e2e-validation --provenance "Teammate-shared ONNX export"
```

Adjust `--binary` to `.exe` on Windows. `--require-label person` checks the supplied
repository photo; change or omit it for unrelated photos.

The comparison keeps both programs' outputs plus `comparison.json`. It also tests
an odd-sized copy, a portrait crop, and a blank image. These variants are geometry
checks, not additional independent accuracy examples.

OpenCV builds can round resized pixels differently by one uint8 level. The test
checks that bound, then reruns Python ONNX Runtime on the exact C++ input to check
inference and decoding independently of resizing. Allowed score difference is
0.0001; allowed box difference is 1.01 pixels for outward integer rounding.
Standard Python and C++ runs may differ around the confidence threshold. Both
sets of predictions remain saved so these differences can be reviewed.

The test also rejects wrong class mappings, unsupported exporter metadata and an
inapplicable `--iou` option. A `comparison.json` with `status=passed` confirms all
checks finished; partial runs retain their evidence with `status=running`.

## Validation so far

On October 27, a **locally reproduced** six-class 8.4.189 export passed:

- All eight CTests, including NMS-free xyxy decoding, overlapping rows (no extra
  suppression), mask exclusion, class IDs, invalid rows and earlier smoke demos.
- Four Python reference parser tests.
- A real person photo, its odd-size and portrait variants, and a blank image through
  Python ONNX and C++. One person was detected in each real-photo view; the blank
  returned zero. Visual inspection confirmed the person box.
- Identical-input cross-runtime comparison: maximum score difference about 0.0000022,
  maximum box difference under 0.85 pixels. Class-mapping rejection checks passed.

This is provisional integration validation, not proof about the teammate's actual
binary. The real shared artifact must go through the same commands before declaring
parts 3 and 4 complete for that artifact. No detection accuracy percentage is claimed.

Test real chair/towel/backpack/door/table photos next, including dim lighting, blur
and partially hidden objects. The earlier hat/towel confusion is not fixed by a
file-format change. A confidence score can be high and still wrong. This remains
a single-image CPU prototype; live camera, distance and navigation are separate work.
