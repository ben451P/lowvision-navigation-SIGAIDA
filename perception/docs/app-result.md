# Detection-to-app adapter

`makeAppResult(detections, target)` in `src/app_result.hpp` converts already-filtered
detector output into the frontend's existing `navigator::Result`. It does not run
inference, change the model, select a confidence threshold, or reconstruct masks.

It matches the detector's configured class names, ignoring ASCII case and surrounding whitespace:

- A matching class returns `found` and a message stating it was detected in the image.
- A supported class without a match returns `searching`.
- An unsupported target returns `unavailable`; no new classes or aliases are added.
- An empty target or malformed detection record returns `invalidFrame`.

Distance is always `-1` (unknown). Visual detection does not establish arrival,
direction, distance, or hazard status. This adapter is for perception-only guidance;
the combined backend must prioritize hazard output when that module is integrated.

## Contract source

`integration/frontend/NavigatorBackend.hpp` is an unchanged snapshot from
`frontend/main` commit `248b9d9dac0a26de6f177ad0990edadd36e8e992`, originally at
`LowVisionApplication/ios/BlindNavigator/Backend/NavigatorBackend.hpp`.
It preserves the actual frontend types rather than defining lookalike types.
When integrating into the app, use a single shared copy of this header; do not
include both copies in the same translation unit. The header's `Backend::process`
declaration is not implemented by this adapter.

## Example

```cpp
#include "app_result.hpp"

// detections comes from detect(session, preparedImage).
auto result = makeAppResult(detections, "chair");
// result.status, result.message, result.distanceMeters feed the app's result bridge.
```

The `app_result_contract` CTest checks matching, missing and unsupported targets,
normalization, unknown distance, and malformed detections without a model file.
Run `ctest --test-dir perception/build -R app_result_contract --output-on-failure`.

## Run it on a real image

From the repository root in PowerShell, use a matching candidate executable and
ONNX. The build and model paths below are from the
[23-class candidate handoff](expanded-vocabulary.md).

```powershell
.\perception\build\vocab-23-win\detect_image.exe `
  perception/build/model-23-v3/yoloe-26n-seg.onnx `
  perception/assets/original.png perception/build/candidate-app-detections.png person
```

This runs preprocessing, inference, decoding, and the adapter, and saves an
annotated image. After the usual detection list it prints:

```text
App result:
  status: found
  message: Person detected in the current image.
  distanceMeters: -1
```

The candidate detects a person in the supplied sample. Try `"water bottle"`
to see `searching` on that sample, or `toaster` to see `unavailable`. The two
water bottle photos in the handoff also returned `searching` because the model
missed the bottles.
An empty/whitespace target produces `invalidFrame`. Target lookup ignores ASCII
case and surrounding whitespace. Without a target, the command retains its
original detection-list/image behavior.

These are human-readable diagnostics for the in-process result, not a new network
protocol. App statuses (including `unavailable` and `invalidFrame`) are printed
with exit code 0 when image processing and saving succeed. Model, input-image,
output-write, and command-usage failures return a nonzero code.

The optional `yoloe_cpp_python_parity` test checks the real-image result fields,
normalization, supported-but-missing and unsupported targets, empty targets, and
image output, alongside the existing detection parity checks. It needs the local
model and model-prep Python environment described in the README.

The iOS `Backend::process` still does not call the adapter. Live NV12 camera
conversion, model/dependency packaging, and iOS build verification remain later
bites. No iOS compatibility or live guidance claim follows from these tests.
