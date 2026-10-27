# SIGAIDA perception project instructions

## Purpose

- This is a small C++20 OpenCV and ONNX Runtime project. The intended pipeline is preprocessing -> ONNX inference -> postprocessing -> object detections.
- Keep changes incremental, understandable, and limited to the task. Current demos and detector assumptions are provisional, not a required final architecture.
- The CMake source directory is `perception/`; build output belongs in `perception/build/`.

## Repository map

- `perception/src/preprocess.*` converts a BGR image to resized RGB float32 CHW data for the current paths.
- `perception/src/detector.*` wraps ONNX inference and currently parses a YOLOv8-style `[1, 4 + classes, candidates]` output with class-agnostic NMS. `detect_image.cpp` selects the legacy path or the tagged YOLOE path.
- `perception/examples/opencv_demo.cpp` provides grayscale and 32x32 darkening integration demos. `perception/models/darken_image.onnx` is an image-to-image smoke model, not a detector.
- `perception/src/yoloe_detector.*` handles metadata-validated raw YOLOE and the team’s six-class 8.4.189 NMS-free export. Raw outputs use class-aware NMS; NMS-free rows are already xyxy and must not get extra NMS. `perception/tools/export_yoloe.py` creates that contract; `run_cpp_pipeline.py` caches exports and calls C++.
- `perception/tools/onnx_reference.py` runs the team ONNX export directly and saves permanent reference artifacts. `tests/verify_e2e_integration.py` compares native results with those references. Do not claim teammate-artifact validation from a locally reproduced model.
- `perception/tests/` and CTest verify demos, CLI errors and YOLOE postprocessing. `verify_yoloe_integration.py` separately compares real-model inference and requires downloaded/exported weights.
- `perception/tools/create_model.py` optionally regenerates the darkening model; Python `onnx` is not required to build or run the C++ targets.
- `perception/CMakeLists.txt`, `vcpkg.json`, and `README.md` define build dependencies and usage. Check the README against code when behavior matters.

## Perception changes

- Identify the actual model contract before changing detector behavior: input names, type, dimensions, color order, resize or letterbox rule, normalization, output names and layout, score semantics, coordinate system, and class labels. Ask for missing details rather than assuming the smoke model or provisional YOLOv8 parser matches.
- Keep preprocessing and box coordinate reversal consistent. The legacy path stretches images; YOLOE letterboxes and reverses padding plus the rounded horizontal/vertical resize gains.
- Check tensor shapes and bounds before reading output data. Keep buffers wrapped by OpenCV or ONNX Runtime alive through their use.
- Prefer small, explicit functions and limited dependencies. Add focused tests for behavior changes. A detector integration test needs a known detector model and expected detections; the current image smoke test is not detector validation.

## Workflow

- Inspect `git status` and preserve existing user changes. Keep generated builds, vcpkg packages, and output images out of commits.
- Use `cmake -S perception -B perception/build` with the platform's vcpkg toolchain options from the README, then `cmake --build perception/build` and `ctest --test-dir perception/build --output-on-failure` for relevant code changes.
- Follow `perception/.clang-format` (LLVM style, 4-space indentation, 100-column limit). For documentation-only edits, check the diff; a build is unnecessary unless a factual claim needs verification.
