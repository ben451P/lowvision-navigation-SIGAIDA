# Instance masks checkpoint and handoff

Checkpoint prepared November 5, 2026. The decoder and synthetic contract tests are ready
to commit as an incremental change. The complete instance-mask feature is still in progress.

## What is implemented

- `PreparedImage::resizedSize` retains the actual rounded content dimensions. The decoder
  validates content bounds and centered padding before using the transform.
- `Detection::mask` owns an original-image `CV_8UC1` image containing only 0 and 255.
  Empty masks stay attached to confident detections; overlapping instances remain separate.
- `reconstructMask` in `src/detector.cpp` combines 32 coefficients with the 32 prototype
  planes, removes exact letterbox padding, resizes float logits, thresholds strictly above
  zero, and crops to the restored box. Float intermediates are processed one instance at a time.
- Mask crop endpoints come directly from restored xyxy coordinates, using clipped, half-open
  pixel bounds. They are not reconstructed from a rounded integer box.
- Existing public function signatures, confidence filtering, float boxes, metadata validation,
  and no-extra-NMS behavior are preserved. No runtime dependencies were added.
- `drawDetections` still draws boxes and labels. Both image and camera detection now compute
  masks, but neither displays them. Raw camera preview still bypasses inference.

## Contract to preserve

Use the validated SIGAIDA YOLOE export with Ultralytics **8.4.189** and its existing 15 labels:
`images` float32 `[1,3,640,640]`, `output0` float32 `[1,300,38]`, and `output1` float32
`[1,32,160,160]`. Prediction rows are xyxy/confidence/class followed by 32 mask coefficients.
Preprocessing uses centered padding 114, ties-to-even resize rounding, and RGB float32 CHW.
Confidence is strictly greater than the configured threshold (default 0.25).

The intended reference is the pinned Python `ultralytics.utils.ops.process_mask_native`,
with `scale_masks` and `crop_mask`. Call the utility directly when comparing masks:
`SegmentationPredictor` filters out empty masks, whereas our decoder deliberately retains them.
Convert Python's 0/1 mask values to the C++ 0/255 convention before comparison.

The official general C++ example was evaluated for reuse. Its inspected implementation uses
top-left zero padding, integer boxes, and sigmoid before resizing, so it cannot replace our
helper unchanged. See the reuse checkpoint in the [implementation plan](../../docs/superpowers/plans/2026-11-04-instance-masks.md)
for the source link and a numeric counterexample. Our port's real-model mask equivalence is
still unverified; following the same algorithm alone does not establish pixel parity.

## Verification at this checkpoint

The x64 Release Ninja build succeeded. All three configured CTests passed:

- `camera_preview_cli`: help/argument handling without camera capture.
- `yoloe_contract`: existing preprocessing/box checks plus synthetic mask coefficient,
  instance separation, padding, crop, empty-mask, overflow, and ownership checks.
- `yoloe_cpp_python_parity`: existing real-model preprocessing, class, score, box, CLI image,
  and incompatible-metadata regression checks. **It does not compare mask pixels yet.**

The final run completed with 3/3 tests passing in 28.80 seconds. Independent read-only code
review found no actionable correctness issues in this scope. Physical-camera checks,
real-model mask parity, visual mask inspection, and performance measurements remain unrun.

## Resume here, in small reviewable bites

1. **Add real-model mask parity before rendering.** Extend `tests/compare_cpp.py` and the
   integration mode of `tests/test_yoloe.cpp`. Keep all 38 prediction fields until retained
   rows and coefficients are aligned; preserve the existing box reference. Generate masks
   through the pinned native-mask utility and compare each instance, including original,
   landscape, portrait, and odd-padding fixtures. Keep exact synthetic boundary assertions;
   the plan specifies the separate real-model IoU criterion and file interface.
2. **Render masks in the shared drawing function.** Add deterministic per-instance translucent
   fills, then labels. Test background preservation, overlap order, and invalid mask shape/type.
   Inspect a saved result before checking camera `--once` and bounded `--live` behavior.
3. **Measure and document limits.** Final masks retain `N * width * height` bytes, in addition
   to images and float intermediates. Measure full-resolution/high-detection decoding and
   drawing cost before choosing ROI-only storage or optimizing. `inferenceMs` measures
   `session.Run()` only; use the existing detector-inclusive and loop timing reports too.

Detailed tasks and acceptance criteria are in the [plan](../../docs/superpowers/plans/2026-11-04-instance-masks.md)
and [design](../../docs/superpowers/specs/2026-11-04-instance-masks-design.md). Tasks 1–2 are
complete; bring the mask-parity portion of Task 4 ahead of Task 3. Stop after each bite for review.

## Reproduce locally

Follow the [README](../README.md) for the x64 developer shell, vcpkg configuration, and local
model-prep setup. Model weights, manifest, vocabulary, Python environment, installed packages,
build outputs, and annotated images are ignored and must be recreated on a teammate's machine.
Use the existing model preparation/hash-validation workflow; do not substitute an arbitrary export.

From the repository root, after configuring the build with the README's toolchain options:

```powershell
cmake -S perception -B perception/build `
  -DSIGAIDA_TEST_PYTHON="$PWD/perception/model-prep/.venv/Scripts/python.exe"
cmake --build perception/build
ctest --test-dir perception/build --output-on-failure
```

Use the README's `.venv/bin/python` path on Linux; this checkpoint was tested on Windows only.
The local build reuses installed dependencies with `VCPKG_MANIFEST_INSTALL=OFF`; a fresh machine
must first install them normally. Mixed Visual Studio/Ninja cache settings occurred locally.
If this recurs, follow the README's build reset/configuration instructions rather than relying
on old executables. There is no tracked CMake or dependency-manifest change in this checkpoint.

## Commit boundary

Suggested commit: `feat(perception): decode instance masks with contract tests`

Include the five changed source/test files, `perception/README.md`, `perception/docs/detector.md`,
this handoff, and both `docs/superpowers/` plan/design files. The plan/design files were initially
untracked, so ensure they are included. Exclude all generated/local artifacts listed above.
No commit, staging, push, or PR was performed while preparing this checkpoint.
