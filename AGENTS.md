# SIGAIDA perception project instructions

## Purpose

- This is a small C++20 OpenCV and ONNX Runtime project. The intended pipeline is preprocessing -> ONNX inference -> postprocessing -> object detections.
- Keep changes incremental, understandable, and limited to the task. Current demos and detector assumptions are provisional, not a required final architecture.
- The CMake source directory is `perception/`; build output belongs in `perception/build/`.

## Repository map

- `perception/src/preprocess.*` letterboxes a BGR image to 640x640 RGB float32 CHW data and retains the scale/padding for box reversal.
- `perception/src/detector.*` validates and runs the fixed SIGAIDA YOLOE-26n export: `images` `[1,3,640,640]`, `output0` `[1,300,38]` xyxy/confidence/class/mask rows and `output1` `[1,32,160,160]` prototypes. It decodes boxes without extra NMS; masks are not reconstructed. `detect_image.cpp` provides the CLI.
- `perception/tests/` provides model-independent preprocessing/decoder CTest checks and an optional real-model C++/Python parity test enabled with `SIGAIDA_TEST_PYTHON`. The latter requires the model-prep environment and the validated local ONNX/manifest artifacts.
- `perception/CMakeLists.txt`, `vcpkg.json`, and `README.md` define build dependencies and usage. Check the README against code when behavior matters.

## Perception changes

- Identify the actual model contract before changing detector behavior: input names, type, dimensions, color order, resize or letterbox rule, normalization, output names and layout, score semantics, coordinate system, and class labels. Ask for missing details rather than assuming a different export matches the current contract.
- Keep preprocessing and box coordinate reversal consistent. The current code uses centered letterboxing with padding 114; reverse the actual left/top padding and shared resize scale.
- Check tensor shapes and bounds before reading output data. Keep buffers wrapped by OpenCV or ONNX Runtime alive through their use.
- Prefer small, explicit functions and limited dependencies. Add focused tests for behavior changes. A detector integration test needs a known detector model and expected detections; a successful build alone is not detector validation.

## Workflow

- Inspect `git status` and preserve existing user changes. Keep generated builds, vcpkg packages, and output images out of commits.
- Use `cmake -S perception -B perception/build` with the platform's vcpkg toolchain options from the README, then `cmake --build perception/build` and `ctest --test-dir perception/build --output-on-failure` for relevant code changes.
- Follow `perception/.clang-format` (LLVM style, 4-space indentation, 100-column limit). For documentation-only edits, check the diff; a build is unnecessary unless a factual claim needs verification.
