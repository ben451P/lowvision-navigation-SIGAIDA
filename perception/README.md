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

Output directories must already exist.

This demo verifies basic OpenCV and ONNX Runtime integration. It is not an object-detection demonstration.

## 4. YOLOE-26n Model Preparation

The project uses a pretrained `yoloe-26n-seg.pt` model from Ultralytics, configured with six SIGAIDA target classes.

### Target Classes

| Class ID | Class Name |
| -------- | ---------- |
| 0        | person     |
| 1        | chair      |
| 2        | table      |
| 3        | door       |
| 4        | towel      |
| 5        | backpack   |

### Completed Work

1. Loaded the pretrained YOLOE-26n PyTorch checkpoint.
2. Configured the six target classes using `model.set_classes()`.
3. Saved the vocabulary embeddings in `sigaida_vocab.npz`.
4. Exported the configured model to ONNX.
5. Validated the ONNX graph and inspected its input/output specifications.

### Exported Model Specifications

| Property | Value |
| -------- | ----- |
| Model | YOLOE-26n-seg |
| Ultralytics version | 8.4.189 |
| ONNX opset | 18 |
| Input name | `images` |
| Input shape | `[1, 3, 640, 640]` |
| Input precision | FP32 |
| Batch size | 1 |
| Dynamic dimensions | False |
| End-to-end | True |
| NMS export setting | False |
| First output | `output0`: `[1, 300, 38]` |
| Second output | `output1`: `[1, 32, 160, 160]` |

The export uses the YOLO26 NMS-free prediction path and includes segmentation outputs.

The ONNX graph passed structural validation. Actual inference results and output interpretation still need to be tested.

### Reproducing the Model

For complete instructions on Python environment setup, vocabulary configuration, ONNX export, and model inspection, see:

**[YOLOE Model Preparation Guide](model-prep/README.md)**

The exported ONNX file is located at:

```text
perception/models/yoloe-26n-seg.onnx
```

If the model file is excluded from Git, it must be shared separately with teammates.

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

CTest currently covers:

- Grayscale pixel checks.
- Darkening model output.
- Expected CLI error paths.

These tests verify parts of the C++ infrastructure but do not validate actual object detections.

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
