# Instance Masks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Return an original-image binary mask per retained detection and render instance fills in image and camera detection modes.

**Architecture:** Extend the existing preprocessing metadata and `Detection` structure, reconstruct masks in the shared decoder, and draw them in the shared renderer. Follow the pinned native-mask resize/crop sequence using exact preprocessing geometry and validate it against Python; retain the existing detection filtering behavior.

**Tech Stack:** C++20, OpenCV, ONNX Runtime; existing Python model-prep environment with Ultralytics 8.4.189, PyTorch, NumPy, and ONNX Runtime for optional parity.

**Spec:** `docs/superpowers/specs/2026-11-04-instance-masks-design.md` (proposed alongside this plan).

## Global Constraints

- C++20, existing OpenCV and ONNX Runtime dependencies; no new runtime dependencies.
- Keep input `images` FP32 `[1,3,640,640]`, `output0` FP32 `[1,300,38]`, and `output1` FP32 `[1,32,160,160]`.
- Keep the pinned Ultralytics `8.4.189` metadata and 15-class vocabulary validation.
- Keep strict confidence `> 0.25` by default, model order, existing box reversal/clipping, and no additional NMS.
- Keep centered letterboxing with padding 114 and ties-to-even resized dimensions.
- Validate shapes, finite values, transform bounds, and output ownership before use.
- Follow `perception/.clang-format`; generated builds, models, environments, and images stay out of commits.

## Review Focus

- Odd padding and one-pixel resized content must preserve alignment: Tasks 1, 2, and 4.
- Fractional boxes, subpixel boxes, and boxes crossing image edges must use the specified half-open pixel crop: Task 2.
- Same-class overlapping instances must keep separate masks; zero-mask detections must keep their metadata: Tasks 2 and 3.
- Returned masks must survive ONNX output destruction and subsequent inference: Tasks 2 and 4.
- Full-resolution images and many retained rows must avoid an all-instance float image stack and expose actual decoding/memory costs: Tasks 2 and 4.

## Files and responsibilities

- `perception/src/preprocess.hpp`, `preprocess.cpp`: retain actual resized dimensions.
- `perception/src/detector.hpp`, `detector.cpp`: owning mask results, reconstruction, geometry validation, and shared mask drawing.
- `perception/tests/test_yoloe.cpp`: model-independent contract/drawing checks and C++ integration runner.
- `perception/tests/compare_cpp.py`: independent Python mask reference and real-model parity fixtures.
- `perception/src/detect_image.cpp`, `detect_camera.cpp`: update explanatory comments if behavior descriptions become stale; existing shared calls provide mask behavior.
- `perception/README.md`, `docs/detector.md`, `model-prep/README.md`: public mask contract, checks, and practical limitations.
- `perception/CMakeLists.txt`: change only if the integration runner invocation or measured parity-test timeout requires it.

No new C++ translation units, export changes, or runtime dependencies are planned.

### Task 1: Preserve exact letterbox content dimensions

**Interfaces:** `PreparedImage` gains trailing `cv::Size resizedSize`; `preprocessRgbChw(const cv::Mat&)` retains its signature. The decoder validates positive content dimensions and that the content rectangle fits inside 640 x 640, with centered borders differing by at most one pixel.

- [x] Inspect `git status`, configure/build with the README toolchain, and run the existing CTest suite before changes. Physical-camera timing baseline remains pending before mask reconstruction.
- [x] Extend `unitTests()` in `perception/tests/test_yoloe.cpp` to assert resized sizes: 640x321 for the existing odd-padding landscape fixture, 321x640 for portrait, 320x640 for the ties-to-even fixture, and 1x640 for the thin fixture.
- [x] Build the new assertions and verify compilation fails because the member is missing.
- [x] Add/populate `resizedSize` in `preprocess.hpp`/`preprocess.cpp`, update all aggregate initializers, and extend `checkInput()` in `detector.cpp` for the content rectangle. Preserve existing scale and box reversal semantics.
- [x] Add rejection cases for zero content dimensions and a rectangle extending beyond 640; assert original RGB/CHW and box checks still pass.
- [x] Run `cmake --build perception/build` and the full `ctest --test-dir perception/build --output-on-failure`; both enabled tests pass.

**Bite 1 evidence:** Baseline rebuilt successfully, with 2/2 CTests passing. New dimension assertions first failed with missing-member error C2039. After retaining the dimensions, the validation test failed with `Invalid content dimensions accepted`; after adding guards, the full build and both CTests passed. Negative cases include zero/negative/oversized dimensions, `INT_MAX` height, and off-center horizontal/vertical content. Real-model parity and camera checks were not run in this bite.

**Execution notes:** The user requested a stop after each small implementation bite for review and learning; stop after Task 1. Reused the current `perception/main` checkout, preserved the existing planning documents, and made no commits. Restored the ignored build folder from mixed Visual Studio/Ninja settings to x64 Release Ninja using the README toolchain. Dependencies were already installed; configured `VCPKG_MANIFEST_INSTALL=OFF` to reuse them. Sandboxed compiler configuration stalled, so the build was run with approved escalation. The camera baseline can still be captured before Task 2 because no mask decoding/drawing has been added.

### Task 2: Decode one owning binary mask per retained detection

**Interfaces:** `Detection` gains trailing `cv::Mat mask` with type `CV_8UC1`, `size() == input.originalSize`, and values in `{0,255}`. Keep existing public function signatures. The private reconstruction helper in `detector.cpp` accepts the retained coefficient pointer, validated prototype pointer, `PreparedImage`, and an integer pixel crop; it returns an owning `cv::Mat`.

- [x] Add synthetic tests using constant/ramp prototype planes and selected coefficients. Assert zero coefficients produce a correctly sized all-zero mask while retaining the detection; positive and negative coefficients select different regions. Use coefficient 31 to catch an off-by-one error at `row[37]`.
- [x] Add two same-class overlapping rows with different coefficient selections; assert two detections and different mask pixels. Existing zero-prototype box tests must continue to retain their detections.
- [x] Build/run the contract target to establish failure before implementation.
- [x] Implement the spec's `160 -> optional 320/640 -> exact unpadding -> original-size float logits -> >0 -> box crop` sequence. Reuse existing OpenCV math/resize operations; construct one float mask at a time. Keep validation ahead of tensor reads and reject non-finite reconstructed logits rather than silently thresholding overflow.
- [x] Add geometry checks with known prototype ramps for square, odd-padded landscape/portrait, one-pixel content, and the existing resized-half tie. Assert foreground markers land in the expected original-image region.
- [x] Add an all-positive prototype and box `(10.2,20.2,3.6,4.6)` in a square image; assert foreground columns 11 through 13 and rows 21 through 24, with zero elsewhere. Check image-edge clipping, a subpixel box with no integer foreground pixels, and strict zero-logit background.
- [x] Add a lifetime check: decode in a nested scope owning tensor backing buffers, destroy those buffers, then verify returned masks; decode another frame and verify previous masks stay unchanged. Test malformed/non-finite tensors and finite multiplication overflow.
- [x] Run the full existing CTest suite. Expect all previously enabled tests to pass without detection-count regressions; optional parity remains box-only until Task 4.

**Bite 2 evidence (2026-11-05):** Baseline CTests passed 2/2. New mask tests failed compilation because `Detection::mask` was absent. After implementation and a test-literal warning cleanup, the complete build passed without warnings and both enabled CTests passed (1.54 seconds). The installed Python source still reports Ultralytics 8.4.189. Real-model mask parity, camera timing, and visual validation remain pending; no camera was opened. Drawing remains unchanged for the next bite.

**Ruling:** Compute the integer crop directly from the restored xyxy endpoints and pass that to the private helper, rather than reconstructing the right/bottom edge from `Rect2f` width/height. This avoids float subtraction/addition shifting an endpoint across an integer pixel; the public detection box contract stays unchanged. README and detector notes were updated now to keep the intermediate behavior accurate. The generated build cache again contained Visual Studio settings without project files and was restored to the same x64 Ninja toolchain. Stop here for user review before Task 3.

### Task 3: Render translucent instance fills in both demos

**Reuse checkpoint (2026-11-05):** Inspected the official C++ `PostprocessSegment` and `Preprocess` in [yolo_postprocess.hpp](https://github.com/ultralytics/ultralytics/blob/main/examples/cpp/common/yolo_postprocess.hpp), alongside the installed 8.4.189 Python `process_mask_native`. The C++ example accepts end-to-end coefficient/prototype outputs, but assumes top-left zero padding, integer boxes, and sigmoid-before-resize. Our contract requires centered padding 114, float boxes, and resizing logits before thresholding. Importing the whole header also brings unrelated task handlers and OpenCV DNN NMS references; our installed OpenCV CMake targets do not include DNN. It cannot be used unchanged with our preprocessing.

A numeric counterexample confirms the mask sequences are not equivalent: the bilinear center of logits `[-10,2;2,2]` is -1 (background), while the center after applying sigmoid to each input is approximately 0.660609 (foreground at 0.5). With scale 1 and top padding 159, our input box y=179 restores to y=20; the example's top-left reversal gives y=179. These demonstrate contract differences, not defects in an example intended for different preprocessing.

**Recommendation:** Keep the small C++ adapter following the pinned Python native-mask algorithm; do not vendor the general C++ example unchanged. Use OpenCV matrix multiplication if simplifying the coefficient sum later, rather than importing all task handlers. Bring the mask-parity portion of Task 4 forward as the next bite, before rendering. This review did not modify runtime code or establish real-model mask parity.

**Interfaces:** `drawDetections(cv::Mat&, const std::vector<Detection>&, const std::vector<std::string>&)` retains its signature. It consumes original-size masks and uses detection-index colors, opacity 0.4, model-order fills, then the existing labels. A size/type mismatch produces a clear error before mask application.

- [ ] Add drawing tests on a constant BGR image with two small separated masks far below label backgrounds. Assert foreground pixels change, selected background pixels remain identical, and different instance indices produce distinct colors even for the same class.
- [ ] Add empty-detection, all-zero mask, overlap-order, and malformed mask size/type cases. Assert all-zero masks do not tint background and repeated calls on identical fresh images are deterministic.
- [ ] Run `yoloe_contract` and observe the foreground assertions fail under box-only drawing.
- [ ] Replace bounding rectangle drawing in `detector.cpp` with the two-pass mask-fill/label rendering. Keep labels anchored to internal boxes and use a fixed small palette, cycling by instance index; this is a frame-local visual identity, not a tracking ID.
- [ ] Update stale source comments in image/camera entry points. Confirm both detection modes use the shared renderer and preview still bypasses inference/drawing.
- [ ] Run the CTest suite. Save and inspect a real-image result for mask alignment, labels, overlaps, and original output dimensions.

### Task 4: Establish Python parity, measure runtime cost, and document behavior

**Interfaces:** Extend the integration runner mode in `test_yoloe.cpp` with an additional file argument containing `N*H*W` uint8 expected mask bytes in retained model-row order (`argc == 6` including executable). Keep its no-argument unit-test mode. `compare_cpp.py` writes this temporary mask file in addition to its existing tensor/row references and passes its path to the runner.

- [ ] Verify the installed model-prep version is 8.4.189 and inspect its native mask helper. Generate reference masks directly with `ultralytics.utils.ops.process_mask_native`, supplying the selected rows' coefficients and the existing reference's restored/clipped xyxy boxes. Do not use `SegmentationPredictor` result filtering or a new box-scaling implementation.
- [ ] Retain all 38 values when selecting Python predictions; compute the existing six-column box reference separately and apply the same nonempty-box filter to coefficients and boxes. Convert reference masks from 0/1 to 0/255 and serialize contiguous bytes; validate expected file length before C++ reads.
- [ ] Extend fixtures to original, 1280x641 landscape, 641x1280 portrait, and 640x321 odd-padding input. Keep classes, confidence (`2e-4`), boxes (`0.2` pixels), and input tensor (`<1e-7`) assertions. Ensure the source image still has an expected person detection and that mask comparisons are not all vacuous.
- [ ] Run the extended parity test before C++ comparison support and confirm it fails with the missing runner argument/comparison support.
- [ ] Add C++ reference-byte loading and per-instance comparison over all three repeated inference iterations. Require exact mask shape/type/binary values; require IoU >= 0.99 for nonempty reference masks and empty actual masks for empty references. Log mismatched pixel count and IoU. Synthetic contract tests retain exact boundary assertions so the real-model tolerance cannot hide a geometry defect.
- [ ] Extend the saved-image smoke check and incompatible-metadata checks; keep camera rejection checks before capture. Run all enabled CTests with the model environment, ONNX, and manifest present.
- [ ] Use existing live-mode timing reports to compare decoder-inclusive time, drawing time, and loop FPS with a recorded pre-change baseline on the same camera/settings. Record retained-mask bytes (`N*W*H`) and a 300-retained-row synthetic decode at a fixed 1280x720 size; confirm there is no `N*H*W` float intermediate. Do not impose an invented FPS target or optimize before measuring.
- [ ] Manually check camera `--once` and bounded `--live`, including exit controls and successive frames. If no camera is available, report these checks as unrun rather than claiming validation.
- [ ] Update the three documentation files to describe masks, the exact transform/threshold/crop order, empty-mask retention, frame-local colors, parity tolerances, memory scaling, and measured limitations. Keep PyTorch/ONNX box-only comparison claims accurate; do not imply that script now validates mask accuracy.
- [ ] Review the final diff and formatting; ensure generated artifacts are excluded. Record validation evidence and any unavailable real-model/camera checks in the implementation handoff.

## Build and verification commands

Use the README's x64 developer shell. Reuse the current build cache/toolchain where suitable; substitute the installed vcpkg path if different from the README example.

```powershell
cmake -S perception -B perception/build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_TOOLCHAIN_FILE="$HOME/Developer/vcpkg/scripts/buildsystems/vcpkg.cmake" `
  -DVCPKG_INSTALLED_DIR="$PWD/perception/vcpkg_installed" `
  -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build perception/build
ctest --test-dir perception/build --output-on-failure

# Enable real-model parity after checking the local model/manifest and Python environment.
cmake -S perception -B perception/build `
  -DSIGAIDA_TEST_PYTHON="$PWD/perception/model-prep/.venv/Scripts/python.exe"
cmake --build perception/build
ctest --test-dir perception/build --output-on-failure
```

Expected enabled checks: `camera_preview_cli`, `yoloe_contract`, and `yoloe_cpp_python_parity`, all passing. A missing optional model environment is a validation gap, not a successful mask integration result.

## Execution boundary

**Verified checkpoint (2026-11-05):** Final checkpoint build
succeeded and all three existing CTests passed, including the real-model box regression
(28.80 seconds total). Independent code review found no actionable correctness issues in Tasks 1–2.
Real-model mask parity remains the first follow-up; no rendering or camera/performance work was
added for this checkpoint. The user authorized committing this checkpoint while holding the
teammate handoff locally, outside the commit.

Implementation is now authorized in small bites, with a user review checkpoint after each bite. Execute sequentially in the current suitable checkout because geometry, masks, drawing, and parity share interfaces. Inspect `git status` before each bite and preserve intervening user changes. Keep any future commits scoped to independently verified tasks; do not commit generated outputs.
