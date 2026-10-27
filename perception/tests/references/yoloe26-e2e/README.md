# Saved reference run — October 27, 2026

Generated `yoloe-26n-seg.onnx` by running the team's unmodified preparation,
export and inspection scripts from `perception/main` commit `31ab001`, using
Ultralytics 8.4.189. Then ran `tests/verify_e2e_integration.py` against it.

- `run-summary.json`: model/checkpoint/vocabulary/text-encoder fingerprints,
  settings, provenance, case comparisons and verification status.
- `*.python.json` and `*.cpp.json`: saved detections on the original photo,
  odd-sized resize, portrait crop and blank image.
- `original-python.jpg` and `original-cpp.jpg`: annotated repository sample.
  The source photo is `perception/assets/original.png`.

All cases passed. Each real-photo view detected one person; the blank returned
zero. Visual inspection confirmed the person box. The six-class model does not
include microphone, so no microphone prediction is expected from this configuration.

When given identical pixels, the largest Python/C++ score difference was about
0.0000022, and box differences were under 0.85 pixels. The standard Python and
C++ JSON files use their own image preprocessing and can differ slightly because
OpenCV builds round resized pixels differently. `run-summary.json` describes the
controlled comparison; it does not promise byte-identical standard-run results.

This is evidence that the pipeline works on these examples, not a measure of
accuracy on all six object categories. Review real chair/towel/table/door/backpack
photos, blur, dim lighting and occlusion before drawing broader conclusions.

Regenerate the model with the team scripts and follow
[the inference guide](../../../model-prep/INFERENCE.md) to reproduce the checks.
Re-exported files can have a different hash due to embedded timestamps; record the
fingerprint of the file actually tested. Large raw tensors and model files are not
committed; the comparison runner saves them in its local results directory.
