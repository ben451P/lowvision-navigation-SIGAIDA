# Week 4 validation and limitations — October 22, 2026

Based on the team's `perception/wk2-setup` commit `6502989`.
Review branch: `codex/perception-wk4-basic`.

## What is implemented

- A self-contained Colab notebook and Python baseline accept a photo plus object
  descriptions and save a labeled image, JSON detections and a manual review template.
- An exporter turns those descriptions into a configured YOLOE ONNX model. It embeds
  label order and an explicit, checked model contract.
- The team's C++ program now runs that model with ONNX Runtime. It letterboxes the
  photo, reads object scores without treating segmentation data as classes, removes
  duplicate boxes, maps coordinates back, draws names and writes JSON.
- A helper connects the steps. It caches models by object list and saves each run
  separately. Repeating a list reuses its export; changing a list creates another.
- Existing grayscale, darkening and legacy detector paths remain available.

## Checks performed

**Native build and unit checks:** Release build succeeded on Apple Silicon.
All eight CTests and all five Python input tests passed. These cover the old demos,
CLI errors, RGB normalization, portrait/landscape/odd-size letterboxing, coordinate
restoration, class-aware duplicate removal, mask-channel separation, empty results,
and malformed predictions. Unreadable photos fail before model loading.

**Real model comparison:** Exported YOLOE-26n for `person,microphone` at 640 pixels.
Compared C++ with Python ONNX Runtime and PyTorch on the repository's
`perception/assets/original.png`, an odd-sized resize, a portrait crop and a blank
image. These are three views of one real photo, not a diverse evaluation dataset.

- Every real-photo variant returned one person; the blank returned zero objects.
- With identical input pixels, the largest observed score difference across engines
  was about 0.0000021, and box differences stayed below one pixel (C++ rounds boxes
  outwards to integers). Test limits are 0.0001 score and 1.01 pixels.
- Python and C++ OpenCV builds can differ by one uint8 level while resizing. This
  was checked separately. On the original photo, ordinary Python preprocessing
  gave a person score near 0.849 while native preprocessing gave 0.845; on the
  portrait crop the score difference was about 0.025. Matching package versions
  alone did not remove it. Do not expect identical scores across implementations,
  especially for guesses near the confidence cutoff.
- Invalid confidence flags and unsupported or missing YOLOE contract metadata were
  rejected. Untagged multi-output YOLOE exports cannot fall into the legacy parser.

**End-to-end helper:** Confirmed first export and native detection, reuse of an
existing export, and a separate export after changing to `chair,towel,hat`. The new
list returned zero objects on the person photo. Each run saved an image, JSON,
input/model hashes and a review file without replacing earlier experiments.

**Notebook:** Checked that its embedded code matches the source and Python cells
compile (the Colab `%pip` cell is a notebook magic). Upload/download controls were
not executed locally.

## Actual mistakes observed

| Case | Result | Meaning |
| --- | --- | --- |
| User's chair/towel/hat photo, threshold 0.25 | No objects reported | Real objects can be missed. |
| Same photo, threshold 0.10, `chair,towel,hat` | Chair 0.245 and hat 0.201; towel missed | A lower threshold recovered two guesses but did not find everything. |
| User's screenshot using “rolled towel” | The hat was labeled “rolled towel” at 0.54; real rolled towel still missed | A higher score or more detailed prompt can still be wrong. |
| Repository person/microphone photo | Person detected; microphone missed | Small objects are not reliably detected in this sample. |

The chair/towel/hat observations come from the user's screenshots and reported
runs. They were not independently rerun on the clean original photo. They do not
establish the cause of the failure. The C++ integration has **not** fixed these
recognition errors.

## Remaining limitations

- This is a single-image CPU prototype. It is not a completed blind-navigation
  system: no live camera loop, object tracking, spoken directions, phone integration,
  distance in meters, or safe-path planning is implemented here.
- Prompting changes the search categories; the model does not learn from corrections.
  Native C++ uses a fixed category list per export. Python and the text encoder are
  still needed to prepare a different list. Once exported, C++ inference is offline.
- It can miss objects, confuse visually similar objects, or confidently label the
  wrong region. A model score is not a verified probability of correctness, and
  zero detections does not mean a scene is clear or safe.
- Blur, dim light, occlusion, tiny objects and unfamiliar objects still need systematic
  testing. We have not measured failure rates for these conditions.
- Only YOLOE-26n, 640-pixel CPU inference on this Mac was validated. Larger models,
  other sizes, Windows/Linux, GPU execution and mobile speed have not been validated.
  The C++ parser intentionally supports only the export contract described in the README.
- Only bounding boxes are exposed; segmentation masks are ignored. Long drawn labels
  can be truncated by the existing renderer, and non-English drawn text is limited.
- First-time setup downloads weights and the text encoder. Package versions are
  pinned for key components, but the entire dependency tree and vcpkg baseline are
  not locked; another environment should rerun the validation steps.
- Timing excludes model loading in the native JSON. It is not a phone or end-to-end
  latency benchmark. The existing vcpkg build also emits duplicate ONNX schema
  diagnostics even on successful runs; see the README.

## Tested environment and reproducing the checks

macOS Apple Silicon; Python 3.12; Ultralytics 8.4.183; Torch 2.14.1;
Python OpenCV 4.14.0 (wheel 4.14.0.94); ONNX 1.23.2; Python ONNX Runtime 1.31.0;
C++ OpenCV 4.14.0; C++ ONNX Runtime 1.23.2; nlohmann-json 3.12.0.
Models and text encoder came from official Ultralytics sources.

Build, export and validation commands are in [the perception README](../README.md).
The Colab notebook remains a Python demo; C++ validation uses the native executable.
