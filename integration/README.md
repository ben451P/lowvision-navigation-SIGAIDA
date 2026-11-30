# Integration contract and validation

## Architecture

```text
ARKit iPhone frame (or camera-free replay)
  -> Mac companion HTTP service
  -> persistent C++ ONNX worker (live only)
  -> latest personal-recognition crop/encoder/store/matcher (optional)
  -> hazard/hazard_filter.py + integration/pipeline.py
  -> spatial_companion (team C++ projection and SQLite storage)
  -> status/message/distance -> iPhone speech and haptics
```

`/frame` accepts an upright JPEG encoded as base64, target, optional personalName,
sessionID, frameID, monotonic timestamp, trackingNormal, cameraToWorld (16 values),
intrinsics (9 values), and optional depth `{width,height,values,confidence}`.
The iPhone sends `imageRotated=true` and `portrait=true`: inference uses a clockwise
rotation of native camera pixels. The companion reverses boxes back to native pixels
before projection, then rotates their boxes for portrait left/center/right guidance.
Image dimensions are obtained from the detector, not trusted from the request.

ARKit matrices are column-major. Depth is camera-axis depth in meters; a median of
at least three high-confidence samples from a 3×3 center patch is required. Camera
coordinates are `(u-cx)*z/fx, -(v-cy)*z/fy, -z`; cameraToWorld transforms this point.
Reported distance is Euclidean range from camera position to that point, not just z.
This center patch can sample background on small/occluded objects and needs device
validation. Instance masks are not used for depth sampling in this adapter.

The companion calls the spatial team’s `BackProject`, `CameraToWorld`, `InsertObject`,
and `UpdateObjectPosition` through `integration/spatial.py`. Column-major ARKit matrices
are converted to the team API’s row arrays. The team’s `objects` table retains wall-clock
`last_seen`; a `companion_sightings` table separately stores ARKit monotonic timestamps
for recency checks. Updates run in one transaction. SQLite positions are keyed by session
and category/personal identity. A remembered
sighting is only mentioned for 30 seconds in the same session, and does not produce
movement instructions. No relocalization or route planning is claimed. The current
server uses an in-memory location database; personal embeddings use the selected
persistent personal-item database. Restarting the AR session discards coordinate
continuity intentionally. General detections cannot count as personal sightings.

`/enroll` consumes the same image payload plus a category and personalName. It requires
exactly one candidate of that category and appends another enrolled view. `/replay`
is enabled only when starting the companion with `--replay`. Live/replay responses
carry `source`, sessionID and frameID; Swift rejects mismatched responses. `/health`
reports mode and whether recognition is enabled. All endpoints require the printed
pairing token in `Authorization: Bearer <token>`.

The Swift worker permits one frame in flight and at most five submissions per second.
Live guidance older than two seconds is rejected; Stop/background/tracking loss cancel
guidance. Slow inference may therefore yield no usable guidance, which must be measured
with the actual model. No performance target is asserted from compile-only checks.

## November 30 model integration

The supplied 15-class export is installed and exercised by the live companion.
See [model validation](MODEL_VALIDATION.md) for its hash, contract, supported classes,
Python/C++ comparisons, and Xcode sample-photo verification. The 23-class path remains
supported; loaded model metadata determines which targets are available.

`POST /sample` runs real inference on `perception/assets/original.png`, returning
`source=sample` and an explicit sample-photo message. Swift validates that source
and displays the result without ARKit capture, enabling a real-model simulator demo.
The endpoint is disabled in replay mode. `/health` now also returns loaded classes.

## November 29 integration update

Fetched all ten upstream branches and tags. The new `origin/spatial` commit `ee65a33`
was merged with history preserved. Other upstream branch tips were unchanged. Every
upstream branch has a matching local branch; the older local `attendance` branch was
fast-forwarded, and a tracking branch was created for `spatial`.

The temporary Python projection and `locations` table have been replaced by the team's
C++ implementation and schema. Added checks reject invalid depth/focal lengths,
nonfinite inputs and malformed transform rows before indexing. The library is required;
there is no silent fallback to the superseded Python implementation.

Build before running the companion, replay, or integration tests:

```bash
cmake -S spatial -B spatial/build
cmake --build spatial/build -j 4
ctest --test-dir spatial/build --output-on-failure
```

Validation: native spatial contract test, 19 integration tests (including HTTP replay,
real SQLite persistence/update/rollback, matrix layout, and identity/session separation),
plus the existing perception and hazard tests. Neural weights remain absent from upstream;
the old darkening smoke model is not an object detector. iOS code is unchanged in this update.

## Earlier checks performed November 25, 2026

- Merged `frontend/main` (base), `perception/main`, `hazard_detection/main`, and
  `ml/object-rec` on `codex/demo-integration`, preserving team commit history.
  Older perception experiment branches are superseded by the current team branch;
  attendance history is unrelated to the app. No spatial branch was present.
- CMake configured and built the actual perception core, desktop demos, and new
  persistent `detect_worker` on Apple Silicon, OpenCV **5.0.0**, ONNX Runtime **1.30.0**.
  All **3 CTests passed**. Real-model parity was not run: no model file is available.
- **10 original hazard tests passed**.
- **16 integration tests passed**: projection/axis signs, depth/confidence validation,
  missing distance, portrait conversion, hazard alias/priority, session reset/expiry,
  stale frames, explicit personal rejection, mode separation, live transport adapter,
  authenticated HTTP replay, enrollment persistence/multiple views and negative matching.
  Personal tests use a deterministic color encoder and real crop/store/matcher code;
  they do not establish neural-encoder quality.
- Original iOS C++ ASan/UBSan contracts and plist/project lint passed.
- Updated Swift/Objective-C++/C++ direct compile/link passed for arm64 iOS 17.
- Full unsigned Xcode simulator and iPhone SDK builds succeeded using Xcode **27.0**.
  The simulator app installed and launched on iPhone 17 Pro / iOS 26.0. Automated UI
  inspection was unavailable; no claim of a completed interactive iPhone walkthrough.

Commands from repository root:

```bash
cmake -S perception -B perception/build -DCMAKE_BUILD_TYPE=Release
cmake --build perception/build -j 4
ctest --test-dir perception/build --output-on-failure
python3 hazard/test_hazard_filter.py
python3 -m unittest discover -s integration/tests -v
LowVisionApplication/scripts/check.sh
LowVisionApplication/scripts/compile_ios.sh
```

The three recognition-adapter tests skip if numpy/Pillow are absent. To run all 16:

```bash
python3 -m venv .venv-integration
.venv-integration/bin/python -m pip install numpy pillow
.venv-integration/bin/python -m unittest discover -s integration/tests -v
```

HTTP tests need permission to bind a loopback socket. They use a random local port,
start a test companion subprocess, and terminate it afterward.

## Acceptance once artifacts arrive

1. Verify the supplied ONNX SHA-256/manifest and supported 15- or 23-class vocabulary. Run the known
   reference image through `detect_image` and `integration.demo`, compare expected
   boxes/classes/scores, then perform the real-model parity checks in the perception guide.
2. Cache the agreed personal encoder and dependencies. Enroll held-out objects using
   3–5 views; test owned object, lookalike, absent object, and negative-example rejection.
3. Sign/install on the target iPhone; pair on trusted Wi-Fi. Test permissions, portrait
   direction, camera/depth alignment, missing depth, speech, VoiceOver and physical haptics.
4. Measure end-to-end inference time and sustained memory/FPS. Verify the two-second
   stale-result limit, Stop/restart, tracking loss, app backgrounding and Mac disconnection.
5. Demonstrate target left/ahead, an in-path chair warning, and same-session recent-sighting
   memory in a supervised setting. Do not present replay as evidence of live accuracy.

Apple references used for the adapter: [camera intrinsics](https://developer.apple.com/documentation/arkit/arcamera/intrinsics),
[world tracking coordinate conventions](https://developer.apple.com/documentation/arkit/understanding-world-tracking),
and [local networking configuration](https://developer.apple.com/documentation/bundleresources/information-property-list/nsapptransportsecurity/nsallowslocalnetworking).
