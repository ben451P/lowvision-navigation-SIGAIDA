> This guide describes the earlier raw-output export. For the teammate’s NMS-free export, see [Parts 3 and 4](../model-prep/INFERENCE.md).

# SIGAIDA C++ perception

## Week 4: photo + descriptions -> C++ detections

**Choose a photo and object names -> Python prepares the model -> C++ finds objects
-> save a labeled photo, detection details and a review template.**

This C++20 project uses OpenCV and ONNX Runtime. The YOLOE path is a basic CPU
prototype, tested on macOS. It supports changing what to look for by exporting a
new model for each object list. It does not learn from mistakes.

For the easiest browser demo, use [the Python/Colab notebook](../prototype/README.md).
See [what was tested and known limitations](../prototype/VALIDATION.md).

## Layout

- `src/`: shared preprocessing, legacy detector, YOLOE parser, and `detect_image` CLI.
- `tools/export_yoloe.py`: prepares a model with your descriptions and embeds its labels.
- `tools/run_cpp_pipeline.py`: exports/caches models, calls C++, and saves each experiment.
- `prototype/`: Python baseline and self-contained Colab notebook.
- `examples/opencv_demo.cpp`: grayscale conversion and a 32x32 image-to-image ONNX integration demo.
- `models/darken_image.onnx`: smoke model that multiplies image values by `0.5`; it is not an object detector.
- `tests/`: pixel checks used by CTest. `tools/create_model.py` optionally regenerates the smoke model with Python `onnx`.

## Build

Requirements: C++20 compiler, CMake 3.20+, Ninja, and vcpkg. The manifest installs OpenCV with JPEG/PNG support, ONNX Runtime and nlohmann-json. Python is not needed for the C++ build. Set the toolchain path to your vcpkg installation.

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

On macOS or Linux, use the same CMake source and build paths with shell continuation `\` and omit the Windows triplet unless needed. Tested on Apple Silicon with OpenCV 4.14.0, ONNX Runtime 1.23.2 and nlohmann-json 3.12.0. Windows and Linux have not been validated for this new YOLOE path.

Example for Apple Silicon:

```sh
cmake -S perception -B perception/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$HOME/Developer/vcpkg/scripts/buildsystems/vcpkg.cmake" \
  -DVCPKG_INSTALLED_DIR="$PWD/perception/vcpkg_installed" \
  -DVCPKG_TARGET_TRIPLET=arm64-osx
cmake --build perception/build
ctest --test-dir perception/build --output-on-failure
```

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

## Run the description-driven C++ pipeline

After building above, set up Python once. Run these commands from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r perception/tools/requirements-export.txt
python perception/tools/run_cpp_pipeline.py /path/to/photo.jpg --prompts "chair,towel,hat"
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. The helper selects the
`.exe` automatically for a Ninja build. Use `--binary` for a different build location.
The first run downloads the model and text encoder and exports ONNX. Git is needed
if Ultralytics installs its CLIP dependency. Keep the same working directory to
reuse downloaded checkpoints. Later runs with the same object list use the cache.

A lower threshold allows more guesses, including wrong ones:

```sh
python perception/tools/run_cpp_pipeline.py /path/to/photo.jpg --prompts "chair,towel,hat" --confidence 0.10
```

Each run creates its own folder under `results/` with `annotated.jpg`,
`detections.json` and `review.md`. The model cache is `results/.model-cache/`.
Fill in the review after looking at the photo; a successful run may have no detections.
Use English object names or short descriptions. OpenCV's drawn text does not support
all Unicode characters, although JSON preserves the labels.

### Export separately, then run C++ without Python

```sh
python perception/tools/export_yoloe.py --prompts "chair,towel,hat" --output perception/models/generated/objects.onnx
./perception/build/detect_image perception/models/generated/objects.onnx /path/to/photo.jpg results/annotated.jpg --json results/detections.json --confidence 0.25
```

Use `perception\build\detect_image.exe` on Windows. Once exported, the native run
requires neither Python nor internet. The chosen descriptions are stored inside
ONNX. To change them, export again. The helper uses the nano model at 640 pixels;
the separate exporter also accepts `--model yoloe-26s-seg.pt` (not validated here)
and `--image-size` (multiple of 32, from 32 to 2048).

### Exact supported model contract

Use the provided exporter, pinned to Ultralytics 8.4.183. Arbitrary YOLOE exports
are rejected. The exporter uses FP32, batch 1, fixed dimensions, opset 17,
`simplify=False`, and **`nms=None`**. In this version `nms=False` switches the model
to a different end-to-end layout and is incompatible with this parser.

- Input `images`: `[1, 3, S, S]`, RGB float32 in `[0,1]`, aspect-preserving resize
  with centered padding of 114. Default `S=640`.
- Output `output0`: `[1, 4 + number_of_labels + 32, N]`. First four channels are
  center-x, center-y, width and height in input pixels, followed by class scores
  and 32 mask coefficients. `N=(S/8)^2+(S/16)^2+(S/32)^2` (8400 at 640).
- Output `output1`: `[1, 32, S/4, S/4]` mask prototypes. Masks are not used here.
- Embedded `sigaida_contract` metadata provides the version, label order and shape.
  C++ checks these before inference, reads only the class channels, removes
  same-class duplicate boxes, and maps boxes back to the original photo.
- Defaults: confidence 0.25, class-aware IoU threshold 0.7, at most 300 detections.
  JSON boxes are integer `[left, top, right, bottom]` original-image pixel bounds;
  left/top round down and right/bottom round up. Scores are not calibrated probabilities.

### Legacy detector compatibility

Untagged models with one input and one output still use the team's provisional
YOLOv8-style parser: float32 `[1,3,H,W]` input and `[1,4+classes,N]` output,
plain resize, RGB normalization and class-agnostic NMS. Default confidence remains
0.4 and IoU 0.45. Labels are numerical because that path has no label metadata.
The included `darken_image.onnx` is an image-to-image smoke model, not a detector.

## Tests and generated files

```sh
ctest --test-dir perception/build --output-on-failure
python -m unittest discover -s perception/prototype -p 'test_*.py' -v
```

CTest covers grayscale/darkening, CLI errors, YOLOE resizing, box restoration,
class-aware duplicate removal, separation of mask channels and malformed predictions.
The real-model comparison is separate because it needs the downloaded weights:

```sh
python perception/tools/export_yoloe.py --prompts "person,microphone" --output perception/models/generated/person.onnx
python perception/tests/verify_yoloe_integration.py --binary perception/build/detect_image --model perception/models/generated/person.onnx --image perception/assets/original.png --require-label person
```

This checks a real photo, two derived aspect/size variants and a blank image. It
compares the native input with Python letterboxing (at most one uint8 level
of rounding difference), then compares C++ against Python ONNX and PyTorch using
identical input pixels (score tolerance 0.0001, box tolerance 1.01 pixels).
`verify_yoloe_decode` must be built beside `detect_image` for its tensor fixture mode.
Invalid CLI flags and unsupported model metadata are also checked.

See [validation details](../prototype/VALIDATION.md) for observed results and the
hat/towel failure. These checks establish software behavior, not overall accuracy.

Build trees, packages, model weights, generated ONNX files and results stay local.
The smoke model can be regenerated with `python perception/tools/create_model.py`.
Format C++ files using `perception/.clang-format`.

Some existing vcpkg ONNX / ONNX Runtime combinations print duplicate
schema-registration diagnostics during inference. On the tested Mac these messages
also occur in the original smoke demo; the detector exits successfully and passes
numerical checks. Do not ignore a nonzero exit code or a missing result file.

Sources: [official YOLOE documentation](https://docs.ultralytics.com/models/yoloe/),
[Ultralytics licensing](https://www.ultralytics.com/license).
