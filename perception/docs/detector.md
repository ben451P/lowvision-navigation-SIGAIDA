# C++ YOLOE detector implementation

See the [main README](../README.md) for setup, run, and test commands.
The [model contract](../model-prep/README.md#tensor-and-image-contract) defines
the exported model format and image preparation rules.

### Source File Guide

The following files in `src/` implement the image-to-detections path:

- [`preprocess.hpp`](../src/preprocess.hpp) defines `PreparedImage`: an owning RGB
  float32 CHW tensor plus the scale, padding, original dimensions, and actual resized content size.
- [`preprocess.cpp`](../src/preprocess.cpp) letterboxes BGR images to 640 x 640 with
  linear interpolation and centered padding of 114, converts BGR to RGB, and
  normalizes to `[0, 1]`. Rounded resize dimensions match Python's ties-to-even rule.
- [`detector.hpp`](../src/detector.hpp) defines `Detection` with a floating-point box,
  confidence, class ID, and an owning original-size `CV_8UC1` instance mask (0/255).
  Boxes use original-image pixels.
- [`detector.cpp`](../src/detector.cpp) validates the pinned export's names, shapes,
  types, task, exporter version, end-to-end flag, and ordered vocabulary. It runs
  ONNX inference, checks both output tensors, filters predictions, restores box
  coordinates, reconstructs instance masks, and draws boxes/class labels. It applies no additional NMS.
- [`detect_image.cpp`](../src/detect_image.cpp) loads the model and image, connects
  preprocessing and inference, prints detections, and saves an annotated image.
  An optional target argument prints the app-facing result from `makeAppResult`.
  Failures return a nonzero exit status.
- [`app_result.hpp`](../src/app_result.hpp) and [`app_result.cpp`](../src/app_result.cpp)
  map filtered detections and a requested target to the frontend's existing result
  type. See the [adapter contract](app-result.md); distance remains unknown.

CMake builds `preprocess.cpp`, `detector.cpp`, and `app_result.cpp` into `perception_core`.
The library links OpenCV core/imgproc and ONNX Runtime. Image-file codecs belong
to the demos and decoder test runner; camera/window modules belong to the camera demo.
`SIGAIDA_BUILD_DEMOS=OFF` omits both desktop demos. `BUILD_TESTING=OFF` additionally
omits test executables, leaving the reusable library as the only project target.
`detect_image` links to that library. This code does not yet provide navigation
instructions, distance estimation, or mask rendering. Instance masks are returned by the decoder.
The separate `detect_camera.cpp` executable provides raw webcam preview using
OpenCV Video I/O and HighGUI. Its `--once` mode loads the detector and displays
and reports detections from one captured frame. Its `--live` mode reuses one
session to detect and draw on successive frames; preview mode does not load a model.
Live mode reports average `session.Run()` duration and overall loop throughput.
See the main README for preview controls and manual camera checks.

### How Predictions Become Detections

1. Letterbox the image to 640 x 640, preserving aspect ratio, and prepare
   float32 RGB `[1, 3, 640, 640]` input named `images`.
2. Run both outputs: `output0` `[1, 300, 38]` and `output1` `[1, 32, 160, 160]`.
   Each prediction row contains `[x1,y1,x2,y2,confidence,class_id,32 mask coefficients]`.
3. Validate shapes, types, finite values, and retained class IDs. Keep confidence
   strictly greater than 0.25; no sigmoid, objectness multiplication, or extra NMS
   is applied to this end-to-end export.
4. Subtract the actual left/top padding, divide by the letterbox scale, clip to
   the original image bounds, and discard empty boxes. Preserve fractional pixels.
5. Return detections in model order and draw them with the configured 15-class
   names. The C++ vocabulary must match [`model_config.py`](../model-prep/model_config.py); mismatched
   model metadata is rejected instead of displaying incorrect labels.

The decoder combines each retained row's 32 coefficients with the prototype planes,
upsamples only enough to remove the exact stored letterbox padding, and resizes float
logits to the original image. It thresholds strictly above zero and restricts foreground
to the restored half-open box. Masks own their storage, use values 0/255, and remain
attached to detections even when entirely background. Drawing still uses boxes and labels.
The C++ runtime checks the tensor and metadata contract;
artifact hashes are checked separately by `inspect_onnx.py`. Generic YOLOv8
outputs and arbitrary YOLO models are not supported by this detector.

## Test coverage

`yoloe_contract` runs without model files or Python. It checks RGB/CHW packing,
normalization, odd padding, portrait and thin images, ties-to-even rounding,
coordinate reversal, clipping, confidence filtering, overlapping predictions,
and rejection of malformed/non-finite tensors and invalid class IDs. Synthetic mask
checks cover weighted coefficients, same-class instance separation, zero logits,
fractional/subpixel/clipped boxes, letterbox geometry, owning storage, and overflow rejection.

The optional `yoloe_cpp_python_parity` test verifies model artifact hashes and
compares the C++ input tensor with Ultralytics/Python (maximum error below `1e-7`).
It compares classes, confidence (absolute tolerance `2e-4`), and original-image
boxes (absolute tolerance `0.2` pixels) with Python ONNX Runtime. It uses the
supplied image and landscape/portrait variants, requires a person detection on
the supplied image, checks CLI image output, and rejects incompatible metadata.
Temporary references and images are cleaned up. An enabled test fails if its
model files or dependencies are missing.

The parity test also checks that live mode rejects stale labels, a changed task,
and a non-end-to-end export before camera capture starts. The README lists manual
checks for webcam frames, exit controls, failures, and timing; these require a
physical camera and are not covered by the automated tests.

These checks establish consistency on the tested inputs. They do not establish
accuracy across all 15 classes or segmentation quality. Real-model mask parity remains
pending; the optional parity test currently compares boxes, not masks. The separate PyTorch/ONNX
comparison is documented in the [model preparation guide](../model-prep/README.md).

## Development notes

Follow [`perception/.clang-format`](../.clang-format) for C++ formatting.
Build directories, vcpkg packages, Python environments, model artifacts, and
output images are local generated files.

Some vcpkg ONNX/ONNX Runtime combinations emit duplicate schema-registration
diagnostics. Check the process exit status and test results; these messages
alone do not establish an inference failure.
