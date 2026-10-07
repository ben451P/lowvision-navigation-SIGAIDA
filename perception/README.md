# SIGAIDA C++ perception

This C++20 project uses OpenCV and ONNX Runtime. The intended path is image preprocessing -> inference -> postprocessing -> object detections. The detector code is provisional; no object-detection model is included yet.

## Layout

- `src/`: shared preprocessing, provisional detector, and the `detect_image` CLI.
- `examples/opencv_demo.cpp`: grayscale conversion and a 32x32 image-to-image ONNX integration demo.
- `models/darken_image.onnx`: smoke model that multiplies image values by `0.5`; it is not an object detector.
- `tests/`: pixel checks used by CTest. `tools/create_model.py` optionally regenerates the smoke model with Python `onnx`.

## Build

Requirements: C++20 compiler, CMake 3.20+, Ninja, and vcpkg. The manifest installs OpenCV with JPEG/PNG support and ONNX Runtime. Python is not needed for the C++ build. Set the toolchain path to your vcpkg installation.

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

On macOS or Linux, use the same CMake source and build paths with shell continuation `\` and omit the Windows triplet unless needed. Previously tested with OpenCV 4.14.0 and ONNX Runtime 1.23.2.

## Run the integration demo

The two-argument mode converts an image to grayscale:

```powershell
.\perception\build\opencv_demo.exe perception\assets\sample.ppm perception\build\grayscale.png
```

The three-argument mode runs the darkening ONNX model:

```powershell
.\perception\build\opencv_demo.exe perception\assets\original.png perception\build\darkened-original.png perception\models\darken_image.onnx
```

The image path is `cv::imread` -> resize to 32x32 -> BGR to RGB -> float32 values in `[0, 1]` -> CHW tensor -> `session.Run()` -> RGB output image. The model halves the values, so the result is approximately half as bright. Output directories must already exist.

## Provisional detector

```text
detect_image <model.onnx> <input-image> <output-image>
```

This path currently requires one float32 input shaped `[1, 3, H, W]` with fixed positive height and width and one float32 YOLOv8-style output shaped `[1, 4 + classes, candidates]`. It resizes without letterboxing, normalizes RGB pixels to `[0, 1]`, interprets boxes as `cx, cy, width, height` in model input pixels, filters scores, and applies class-agnostic NMS. Class IDs are drawn because no class labels are supplied. These choices must be checked against an actual detector before relying on the output.

The included `darken_image.onnx` does **not** meet this contract. No detection test or production detector is included.

## Tests and generated files

CTest covers the grayscale pixels, darkening output, and expected CLI error paths. It does not validate object detections. The smoke model can be regenerated with `python perception/tools/create_model.py` if Python `onnx` is installed.

Build trees, `vcpkg_installed`, and generated output images are local artifacts. To format C++ files, use the configuration in `perception/.clang-format`.

Some vcpkg ONNX / ONNX Runtime combinations print duplicate schema-registration diagnostics during inference. When the process exits successfully and tests pass, those messages do not indicate a failed inference.
