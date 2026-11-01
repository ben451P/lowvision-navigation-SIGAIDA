# Low-vision C++ Perception

This C++20 project uses OpenCV and ONNX Runtime to develop the perception pipeline for SIGAIDA's blind-navigation system.

The intended pipeline is:

```text
Image / Camera
    ↓
Preprocessing (OpenCV)
    ↓
ONNX Runtime Inference
    ↓
Postprocessing
    ↓
Structured Object Detections
    ↓
Downstream SIGAIDA Components
```

The project currently includes a working OpenCV + ONNX Runtime integration demo and a provisional object detector.

A pretrained **YOLOE-26n segmentation model** has also been configured with SIGAIDA's target classes, exported to ONNX, and structurally validated.

**Current status:** YOLOE model preparation and export are complete. Python ONNX Runtime inference testing and integration into the C++ detector are still pending.

## 1. Project Layout

```text
perception/
├── src/                  # C++ preprocessing and provisional detector
├── examples/             # OpenCV and ONNX Runtime demos
├── tests/                # CTest tests
├── tools/                # Utility scripts
├── assets/               # Sample images
│
├── model-prep/           # YOLOE model preparation and export
│   ├── model_config.py
│   ├── prepare_yoloe.py
│   ├── export_yoloe.py
│   ├── inspect_onnx.py
│   └── README.md
│
├── models/               # Model artifacts
│   ├── darken_image.onnx
│   ├── yoloe-26n-seg.pt
│   ├── yoloe-26n-seg.onnx
│   ├── sigaida_vocab.npz
│   └── mobileclip2_b.ts
│
└── CMakeLists.txt
```

Some model artifacts and generated files may be excluded from Git and must be obtained separately.

### Source File Guide

The five files in `src/` implement the provisional image-to-detections path:

- [`preprocess.hpp`](src/preprocess.hpp) declares `preprocessRgbChw`, the shared
  image preparation function used by the detector and the ONNX integration demo.
- [`preprocess.cpp`](src/preprocess.cpp) checks the image format, stretches it to
  the requested size, converts BGR to RGB, normalizes bytes to float32 `[0, 1]`,
  and packs the pixels into an owning CHW buffer: all red pixels, then green,
  then blue. It adds no letterbox padding or mean/std normalization.
- [`detector.hpp`](src/detector.hpp) defines `Detection` and declares `detect`
  and `drawDetections`. A detection contains a box in original-image pixels,
  a confidence score, and a zero-based model class ID.
- [`detector.cpp`](src/detector.cpp) wraps the input buffer in an ONNX tensor,
  runs inference, validates the expected output layout, filters predictions,
  restores box coordinates, and suppresses overlapping boxes. It also implements
  drawing boxes and labels. Inline comments explain tensor indexing, memory
  ownership, coordinate conversion, and non-maximum suppression (NMS).
- [`detect_image.cpp`](src/detect_image.cpp) is the CLI entry point. It loads
  the image and model, checks input dimensions, calls preprocessing and detection,
  prints results, and saves an annotated image. Failures return a nonzero exit code.

CMake builds `preprocess.cpp` and `detector.cpp` into `perception_core`.
Both `detect_image` and `opencv_demo` link to that library, although the demo
uses its preprocessing function rather than its detector parser.

The intended end result is structured object detections for downstream SIGAIDA
components. This code does not yet provide navigation instructions, distance
estimation, or a camera capture loop.

## 2. Build

Requirements:

- C++20 compiler
- CMake 3.20+
- Ninja
- vcpkg

The vcpkg manifest installs OpenCV with JPEG/PNG support and ONNX Runtime.

Python is not required for the C++ build. It is used separately for model preparation and export.

Set the toolchain path to your local vcpkg installation.

From the repository root in Windows PowerShell:

```powershell
cmake -S perception -B perception/build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_TOOLCHAIN_FILE="$HOME/Developer/vcpkg/scripts/buildsystems/vcpkg.cmake" `
  -DVCPKG_INSTALLED_DIR="$PWD/perception/vcpkg_installed" `
  -DVCPKG_TARGET_TRIPLET=x64-windows

cmake --build perception/build

ctest --test-dir perception/build --output-on-failure
```

On macOS or Linux, use the same CMake source and build paths with shell continuation `\` and omit the Windows triplet unless needed.

Previously tested with OpenCV 4.14.0 and ONNX Runtime 1.23.2.

## 3. Run the Integration Demo

The two-argument mode converts an image to grayscale:

```powershell
.\perception\build\opencv_demo.exe perception\assets\sample.ppm perception\build\grayscale.png
```

The three-argument mode runs the darkening ONNX model:

```powershell
.\perception\build\opencv_demo.exe perception\assets\original.png perception\build\darkened-original.png perception\models\darken_image.onnx
```

The image processing path is:

```text
cv::imread
    ↓
Resize to 32×32
    ↓
BGR → RGB
    ↓
Normalize to float32 [0, 1]
    ↓
CHW Tensor
    ↓
ONNX Runtime session.Run()
    ↓
RGB Output Image
```

The model halves the image values, producing an approximately half-brightness output.

The grayscale sample is only 3 x 2 pixels; zoom in to inspect it. The darkening
demo always produces a 32 x 32 image, regardless of the input image size.
Open the generated files from PowerShell with:

```powershell
Start-Process .\perception\build\grayscale.png
Start-Process .\perception\build\darkened-original.png
```

Output directories must already exist.

This demo verifies basic OpenCV and ONNX Runtime integration. It is not an object-detection demonstration.

## 4. YOLOE-26n Model Preparation

The preparation tools use `yoloe-26n-seg.pt` with the 15 ordered SIGAIDA classes
defined in [model_config.py](model-prep/model_config.py). The first six IDs retain
the original mapping. Existing six-class model artifacts need regeneration
before they satisfy the updated contract.

The [model preparation guide](model-prep/README.md) covers the pinned Python
environment, preparation/export commands, artifact hashes, strict ONNX
inspection, preprocessing/output semantics, and PyTorch/ONNX inference comparison.

The export is FP32, batch 1, static 640 x 640, ONNX opset 18, and uses the
YOLO26 NMS-free segmentation path (`nms=False`). Its tensor contract is:

- `images`: `[1, 3, 640, 640]`.
- `output0`: `[1, 300, 38]` (boxes, confidence, class ID, mask coefficients).
- `output1`: `[1, 32, 160, 160]` (mask prototypes).

Generated files live under `perception/models/`. Share matching ONNX files and
their `.manifest.json` files through the team's artifact storage. Structural
validation and single-image runtime parity do not establish detector accuracy
or completed C++ integration.

## 5. Provisional C++ Detector

The existing `detect_image` CLI uses the following interface:

```text
detect_image <model.onnx> <input-image> <output-image>
```

Currently, this implementation expects:

- One float32 input shaped `[1, 3, H, W]` with fixed positive height and width.
- One float32 YOLOv8-style output shaped `[1, 4 + classes, candidates]`.
- Bounding boxes in `cx, cy, width, height` format.
- Class scores requiring confidence filtering and class-agnostic NMS.

Its preprocessing currently:

1. Resizes images without letterboxing.
2. Converts BGR to RGB.
3. Normalizes pixel values to `[0, 1]`.
4. Converts the image into CHW tensor layout.

Class IDs are drawn because no class labels are supplied.

### How Predictions Become Detections

1. The CLI reads the model's input height and width and prepares an RGB CHW buffer.
2. `detect` wraps that buffer as `[1, 3, H, W]` and calls ONNX Runtime. The buffer
   remains alive while the runtime uses it.
3. The parser reads output as `[1, fields, candidates]`. Each field occupies a
   contiguous block of `candidates` floats, so a value is indexed as
   `field * candidateCount + candidate`.
4. For each candidate, it selects the highest class score and discards scores
   below `0.4` by default. Scores are used directly, without sigmoid or a separate
   objectness multiplier. Box coordinates are expected in model-input pixels.
5. It converts center-based boxes to top-left `x, y, width, height`, scales x and y
   independently back to the original image, and clips boxes to the image bounds.
   This reversal matches the current stretched resize; letterboxing would need
   padding reversal as well.
6. It sorts boxes by score and applies class-agnostic NMS. A weaker box is suppressed
   if its intersection-over-union (IoU) with a kept box exceeds `0.45` by default.
   Boxes from different classes can suppress one another.
7. The surviving boxes, scores, and class IDs are returned as `Detection` values.

### Run and Inspect a Compatible Detector

After obtaining a model that satisfies the full contract above, run this from
the repository root, replacing the model path with your actual file:

```powershell
.\perception\build\detect_image.exe `
  "C:\path\to\compatible-detector.onnx" `
  perception\assets\original.png `
  perception\build\detections.png

Start-Process .\perception\build\detections.png
```

The terminal prints the detection count and each prediction's class ID,
confidence, and box as `[x,y,width,height]` in original-image pixels. The saved
image has green boxes and labels such as `class 0 0.87`. A successful exit means
the program completed; detection accuracy requires comparison with known
expected objects and locations. Neither bundled ONNX model satisfies this
provisional detector contract, as explained below.

### Important: YOLOE Integration Is Not Yet Complete

The exported YOLOE-26n model does **not** use the output format expected by the current provisional detector.

Its outputs are:

```text
output0: [1, 300, 38]
output1: [1, 32, 160, 160]
```

The current C++ detector must be adapted to handle the YOLOE output contract, including its NMS-free prediction format and optional segmentation processing.

The input preprocessing and coordinate conversion must also be verified against the YOLOE model's requirements.

**Do not assume that the existing `detect_image` implementation can directly process `yoloe-26n-seg.onnx`.**

The included `darken_image.onnx` is a smoke-test model and does not meet the detector's output contract either.

## 6. Tests and Generated Files

After configuring and building, run the tests from the repository root:

```powershell
ctest --test-dir perception/build --output-on-failure
```

Use `ctest --test-dir perception/build -N` to list tests, or
`ctest --test-dir perception/build --verbose` to see commands and program output.
A successful full run reports seven tests passed and zero failed.

The seven tests are defined in [`CMakeLists.txt`](CMakeLists.txt):

- `opencv_convert` generates `perception/build/grayscale.png` from `sample.ppm`.
- `opencv_verify_pixels` uses [`verify_grayscale.cpp`](tests/verify_grayscale.cpp)
  to check that output is a 3 x 2 single-channel image with the expected luminances.
- `opencv_onnx_darken` runs the smoke model and generates `perception/build/darkened.png`.
- `opencv_verify_darken` uses [`verify_darken.cpp`](tests/verify_darken.cpp)
  to check that output is 32 x 32, nonzero, and approximately half the resized
  input's brightness, allowing for pixel rounding.
- `opencv_missing_input`, `opencv_missing_arguments`, and `opencv_bad_output`
  check expected `opencv_demo` failures. They pass when the process exits with
  a failure status; they do not check the exact error text.

CTest fixtures generate each image before its pixel verifier runs. These tests
verify parts of the C++ infrastructure but do not exercise `detect_image` or
validate actual object detections. Detector integration testing requires a known
compatible model, input images, and expected detections.

The smoke model can be regenerated with:

```powershell
python perception/tools/create_model.py
```

This requires the Python `onnx` package.

Build trees, `vcpkg_installed`, Python virtual environments, and generated output images are local artifacts.

To format C++ files, use:

```text
perception/.clang-format
```

Some vcpkg ONNX / ONNX Runtime combinations print duplicate schema-registration diagnostics during inference. When the process exits successfully and tests pass, those messages do not indicate failed inference.

## 7. Current Development Status

| Component | Status |
| --------- | ------ |
| C++ / CMake setup | Complete |
| OpenCV integration demo | Complete |
| ONNX Runtime smoke test | Complete |
| YOLOE PyTorch preparation | Complete |
| YOLOE ONNX export | Complete |
| ONNX structural inspection | Complete |
| Python ONNX inference validation | Pending |
| C++ YOLOE inference integration | Pending |
| Detection postprocessing | Pending |
| End-to-end detection validation | Pending |

The next development steps are to validate YOLOE inference with real images, establish reference detections, and integrate the verified model into the C++ perception pipeline.
