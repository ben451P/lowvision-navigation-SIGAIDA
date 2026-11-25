# Expand the perception vocabulary to 23 classes

> Execute one bite at a time and pause after each for review. Use `superpowers:executing-plans` for implementation.

**Goal:** Let the perception pipeline recognize eight additional everyday objects, starting with water bottle.

**Approach:** Reuse the YOLOE-26n checkpoint and the existing Python model preparation scripts. Export a candidate separately, build the matching C++ detector, then check real photos before presenting the model for handoff.

**Scope:** Preserve IDs 0–14. Append IDs 15–22 in this order: `water bottle`, `phone`, `keys`, `wallet`, `mug`, `eyeglasses`, `shoes`, `umbrella`. Keep the existing OpenCV/ONNX Runtime pipeline, preprocessing, confidence threshold, mask behavior, and app result format. iOS integration is a separate task.

## Bite 1 — Export the candidate model

**Review:** A validated ONNX and manifest with the exact 23 labels and the original tensor contract.

- [x] Check the working tree and record the baseline ONNX hash and vocabulary. Preserve the existing user edit in `perception/model-prep/model_config.py`.
- [x] Append the eight prompts to `CLASSES` in `perception/model-prep/model_config.py`. Run the existing Python model prep tests with the pinned environment.
- [x] Stage the existing checkpoint and text encoder in `perception/build/model-23`. Run `prepare_yoloe.py`, `export_yoloe.py`, and `inspect_onnx.py` with `--models-dir perception/build/model-23` from the repo root (pass the scripts by their paths under `perception/model-prep`).
- [x] Check the label order, artifact hashes, `images` input `[1,3,640,640]`, and outputs `[1,300,38]` and `[1,32,160,160]`. Verify the original ONNX and manifest are intact. Report the candidate path and hash. The existing C++ build will still expect 15 labels at this checkpoint.

**Result (2026-11-22):** All 7 Python tests passed. The manifest test now checks that `elevator` retains ID 14 after appending the new labels. ONNX inspection passed, including the 23 ordered labels, float tensor shapes and manifest hashes. Detection on real photos remains for a later bite.

- Candidate `perception/build/model-23/yoloe-26n-seg.onnx` SHA-256 `3e2ce04f56270abc0be405957c263fe8d9095939760c5937ee9c276f967b6008`
- Baseline `perception/models/yoloe-26n-seg.onnx` SHA-256 `39c5a5daefd4a301193b7701f38f90c3f0b7f1ff3a07d36009b1af0ba58b051c`. The ONNX, manifest and vocabulary files still match their pre-export hashes.

## Bite 2 — Accept the candidate in C++

**Review:** A runnable Windows detector and parity checks against the candidate model.

- [x] Update `perception/tests/test_app_result.cpp` to check `found` with a synthetic water bottle detection at ID 15 and `searching` when it is absent. Keep `unavailable` coverage with an unsupported target such as `toaster`. Update the first out-of-range ID from 15 to 23 in the adapter and decoder tests.
- [x] Append the same labels to `yoloeClassNames()` in `perception/src/detector.cpp`. Keep the exact ordered metadata check. Leave the app adapter API as it is.
- [x] Let `perception/tests/compare_cpp.py` accept an optional `--models-dir` like the prep tools. Keep its existing default folder. Use `toaster` for the unsupported-target case. Keep the expected person detection, app output, and invalid model checks.
- [x] Build using the existing Windows dependencies. Run the regular CTest checks other than the default-path parity test. Run `compare_cpp.py` directly with the built runner and demos and the candidate `--models-dir`. Confirm the new detector rejects the original 15-class model with the metadata error.

**Result (2026-11-22):** The new decoder and adapter checks failed against the old vocabulary and passed after the C++ label update. All 3 CTest checks passed in the Windows x64 Release build at `perception/build/vocab-23-win`. C++/Python parity passed on the original sample and its landscape and portrait variants. The new binary rejected the 15-class ONNX with `Unexpected YOLOE metadata: names`.

The original sample returned `searching` for `water bottle` on the candidate. At the CLI's printed precision, the person class, confidence (`0.8575`) and box matched the baseline. The two outputs are saved as `baseline-person.txt` and `candidate-person.txt` in `perception/build/model-23`. The previous Windows executable and baseline artifact remain available for comparisons in Bite 3.

## Bite 3 — Check detection on real photos and prepare the handoff

**Review:** Annotated examples, the result for each photo, and a recommendation on whether to adopt the candidate.

- [x] Run the two bottle positives, the mug-only negative, and a positive example for each other new class. Inspect boxes and record results. The two bottle positives did not meet the expected `found` behavior. The mug control passed for `water bottle`.
- [x] Compare the original person sample and a dining-room photo with the baseline, and hold the candidate for review. Both builds agreed on person and chairs and missed the dining table.
- [x] Update the current model-prep, detector, and app-result instructions with the matching model and code requirement. Keep the earlier iOS report as a dated validation record. Include the exact list, candidate SHA-256, regeneration commands, and actual checks in the handoff. Keep generated model files and test images out of Git.

**Result (2026-11-22):** The checks are complete. The candidate missed both water bottles, detected the umbrella, and missed the other six added targets in their sample photos. Keep the 15-class build as the delivery baseline. See the [candidate handoff](../../../perception/docs/expanded-vocabulary.md) for sources, confidence scores, and reproduction commands.

These photos are smoke tests. Broader accuracy and Apple-device performance need their own validation.
