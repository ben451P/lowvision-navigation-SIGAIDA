# 23-class perception candidate handoff

On November 22, 2026, the initial and revised 23-class exports ran through the
C++ pipeline on Windows. The revised prompts improved several everyday targets.
Water bottle detection still misses most positives and mistakes other bottles
for water bottles. Keep the 15-class model and its matching C++ build as the
delivery baseline. Use the revised candidate for further evaluation.

## Model and build

- IDs 0–14, in order: `person`, `chair`, `table`, `door`, `towel`, `backpack`,
  `stairs`, `curb`, `pole`, `bicycle`, `car`, `crosswalk`, `trash can`,
  `traffic cone`, `elevator`.
- IDs 15–22, in order: `water bottle`, `phone`, `keys`, `wallet`, `mug`,
  `eyeglasses`, `shoes`, `umbrella`.
- Initial candidate ONNX: `perception/build/model-23/yoloe-26n-seg.onnx`.
  SHA-256 `3e2ce04f56270abc0be405957c263fe8d9095939760c5937ee9c276f967b6008`.
  The matching `yoloe-26n-seg.manifest.json` is beside it.
- Revised candidate ONNX: `perception/build/model-23-v3/yoloe-26n-seg.onnx`.
  SHA-256 `442dfae4c63c866c524d905d5162dcd3711c17867444e267f69cad27e93d67c2`.
  Its manifest records both the ordered app labels and the ordered text prompts.
- Candidate C++ build: `perception/build/vocab-23-win`, Windows x64 Release.
  The candidate source expects exactly these 23 labels in this order.
- Baseline: C++ source at `d4f1c9f` paired with the previous 15-class ONNX.
  Baseline ONNX SHA-256 `39c5a5daefd4a301193b7701f38f90c3f0b7f1ff3a07d36009b1af0ba58b051c`.
  The original model under `perception/models/` still matches that hash.

All seven model preparation tests and three Windows CTest checks passed. The
C++ and Python ONNX Runtime outputs agreed on the repository sample and its
portrait and landscape variants. The candidate C++ build rejected the baseline
ONNX at the ordered metadata check. The [November 15 Apple readiness report](ios-readiness.md)
documents the earlier delivery baseline. This candidate was tested on Windows.

## Initial real-photo checks

These were smoke tests on nine public photos. The production cutoff remained
strictly greater than `0.25`. The local build folder contains the inputs under
`perception/build/model-23/photo-check/input/` and the CLI's annotated PNGs and
text output under `perception/build/model-23/photo-check/output/`. The files
are local artifacts. The links below identify the original photos.

- **Clear water bottle:** `searching`. The visible bottle was missed and the
  person was detected at `0.774132`. [Photo](https://www.pexels.com/photo/photo-of-person-holding-clear-plastic-bottle-4720245/)
- **Reusable steel water bottle:** `searching`. The bottle was centered and
  visible, and the CLI returned zero detections. [Photo](https://www.pexels.com/photo/a-black-and-stainless-bottle-11031202/)
- **Mug without a water bottle:** `searching` for `water bottle`, as expected.
  It also returned `searching` for the visible `mug`. The only box was a
  `table` at `0.414748`. [Photo](https://www.pexels.com/photo/white-ceramic-mug-filled-with-coffee-beside-coffee-beans-678654/)
- **Phone and eyeglasses:** Both targets returned `searching` on the same desk
  scene. The only box was a `table` at `0.275543`. [Photo](https://www.pexels.com/photo/a-mobile-phone-and-eyeglasses-on-top-of-the-documents-near-the-laptop-8962451/)
- **Keys:** `searching`. Two overlapping `table` boxes covered most of the
  wooden background (`0.571383`, `0.435728`). [Photo](https://www.pexels.com/photo/gray-ikon-keys-on-brown-wooden-surface-14721/)
- **Wallet:** `searching`. The only boxes were `table` (`0.386645`, `0.291565`).
  [Photo](https://www.pexels.com/photo/brown-leather-bifold-wallet-on-white-table-8062357/)
- **Shoes:** `searching`, with zero detections. [Photo](https://www.pexels.com/photo/stylish-sneakers-on-floor-near-rug-at-home-5044314/)
- **Umbrella:** `found`. The box covered the umbrella at `0.788635`. There were
  also boxes for a car and a person. [Photo](https://www.pexels.com/photo/two-person-crossing-the-street-3266634/)
- **Existing classes:** Both builds gave the same printed person detection on
  `original.png` (`0.8575`, same box). Both detected the same three chairs on
  the dining-room photo and missed the visible table. [Dining-room photo](https://www.pexels.com/photo/table-serving-in-dining-room-11414433/)

Python ONNX Runtime confirmed that the highest `water bottle` row scores in the
export's top 300 were `0.038253` and `0.073004` on the two positive photos.
The C++ cutoff therefore explains why neither row reached the app. Unfused
PyTorch inference also returned the same low maximum scores on these photos
within `1e-6`, which places the problem before the C++ adapter.

## Follow-up prompt experiments

The revised export uses `cell phone` for `phone`, `leather wallet` for `wallet`,
`reading glasses` for `eyeglasses`, and `pair of shoes` for `shoes`. The 23 app
labels, IDs, tensor shapes, and confidence cutoff remain the same. In the original
photos these four targets moved from `searching` to correctly boxed detections.
The revised export also removed a false eyeglasses box from the landscape
version of the repository sample. Its person detection matched the initial
export. The separate phone scene gained a correctly localized phone, but both
versions mislabeled the laptop as a phone in that scene. The revised candidate
still missed the second wallet and eyeglasses examples.
[Second phone and eyeglasses photo](https://www.pexels.com/photo/smartphone-on-a-black-surface-8100841/) ·
[Second wallet photo](https://www.pexels.com/photo/brown-leather-wallet-with-currency-on-wooden-table-30704822/)

An intermediate trial used `metal key` and `ceramic cup`. Box review showed
paper clips and a sneaker labeled as keys, and water bottles labeled as mugs,
so the revised export uses the original prompts for those two classes.

The prompt `bottle` raised the two original bottle scores to `0.63` and `0.81`,
but produced scores of `0.92` for wine and `0.84` for shampoo on the first set
of look-alike photos. Combining text with reference-image embeddings did not
distinguish them either. The final export keeps `water bottle` and detects
one of six water bottle photos. It calls the wine and shampoo photos water bottles
on two of seven photos without a water bottle. Those outcomes were also present
in the initial 23-class export. [Detected water bottle](https://www.pexels.com/photo/bottle-of-water-on-table-7765745/) ·
[Wine false positive](https://www.pexels.com/photo/close-up-of-a-red-wine-bottle-9364762/) ·
[Shampoo false positive](https://www.pexels.com/photo/clear-labeled-bottle-on-white-ceramic-sink-12304521/)

A separate PyTorch score check with the larger YOLOE-26s checkpoint did not
resolve the tradeoff. Its best tested bottle phrase, `drink container`, exceeded
the cutoff on five of six positive photos and one of seven negative photos.
This was a prompt comparison on the same photos, before ONNX export.
[Ultralytics YOLOE checkpoint release](https://github.com/ultralytics/assets/releases/tag/v8.4.0)

The revised export passed ONNX inspection, all seven model-prep tests, and
C++/Python parity on the repository sample and both resized variants.
Saved C++ CLI logs and box images for the revised export are under
`perception/build/model-23-v3/photo-check/v3/`. These small comparisons help
find failures. To decide whether to replace the baseline, collect labeled
phone-camera examples of the missing targets and look-alikes, then fine-tune
and test on different examples with the same cutoff.

## Regenerate and run

From the repo root in PowerShell, use the pinned [model-prep environment](../model-prep/README.md).
Prepare in a new directory to retain both tested exports. The export metadata
includes a timestamp, so check the regenerated ONNX against its own manifest.

```powershell
$modelDir = 'perception/build/model-23-v3-repro'
New-Item -ItemType Directory -Path $modelDir
Copy-Item -LiteralPath perception/models/yoloe-26n-seg.pt,perception/models/mobileclip2_b.ts -Destination $modelDir
$python = '.\perception\model-prep\.venv\Scripts\python.exe'
& $python perception/model-prep/prepare_yoloe.py --models-dir $modelDir
& $python perception/model-prep/export_yoloe.py --models-dir $modelDir
& $python perception/model-prep/inspect_onnx.py --models-dir $modelDir
```

Build the current source with the [Windows setup](../README.md), using a separate
build directory such as `perception/build/vocab-23-win` to retain the baseline
executable. With the tested candidate and local photo, reproduce the steel bottle
check as follows:

```powershell
.\perception\build\vocab-23-win\detect_image.exe `
  perception/build/model-23-v3/yoloe-26n-seg.onnx `
  perception/build/model-23/photo-check/input/bottle-steel.jpg `
  perception/build/model-23/photo-check/output/bottle-steel-rerun.png 'water bottle'
```
