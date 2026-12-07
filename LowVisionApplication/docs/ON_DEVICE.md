# Standalone iPad implementation

Branch: `codex/ipad-on-device`, based on `codex/demo-integration`.

Current build: 23 detector categories; world-coordinate object recall with automatically
learned wall/door waypoints; separate personal/spatial clear-memory controls. The final
section documents current behavior and supersedes the earlier manual room-route workflow.

The app now executes the full live runtime locally. It bundles the validated detector,
MobileCLIP2 image encoder, ONNX Runtime, OpenCV, and spatial schema. Personal embeddings
and spatial sightings are stored in Application Support on the device. Named room
ARWorldMaps restore the coordinate space across app launches. No app network permissions or HTTP client are used.
The Mac is needed to build/sign/install, not to run an installed development build
while its provisioning remains valid.

## Changes by team

| Team / existing work | What changed | What was preserved |
|---|---|---|
| Frontend | Activated the Swift → Objective-C++ → C++ live path; removed pairing/replay controls; enabled iPad device family; added loaded-vocabulary picker, on-device model loading/integrity checks, personal enrollment and lookalike controls. | SwiftUI, ARKit frame/pose/depth capture, accessibility labels, speech/haptics, one-frame-in-flight limit, 5 Hz submission ceiling, two-second stale-result rejection, Stop/background/tracking checks, explicit scripted demo. |
| Perception | Linked the original `preprocess.cpp` and `detector.cpp` directly into the iOS target; added build-time native dependency/model staging and mobile tests. Camera conversion now uses Core Image directly rather than JPEG over HTTP. | No edits to detector/preprocessor behavior or weights: RGB float32 CHW, centered 640×640 letterbox with 114 padding, exact tensor/metadata validation, existing 15/23-class vocabulary checks, boxes and mask reconstruction, no added NMS. |
| Personal recognition / ML | Exported `MobileCLIP2-S0 / dfndr2b` image encoder to ONNX; ported crop, resize/center crop, normalization, cosine matching, enrollment, negative examples, and SQLite persistence to `PersonalRecognition.cpp`. | Same public checkpoint, 12% crop padding and 8-pixel minimum, 256×256 RGB preprocessing, normalized embeddings, max similarity over saved views, 0.6 default threshold, strict positive-over-negative rule, 30-negative cap. Python experiments remain unchanged. |
| Hazard detection | Ported the active companion's `hazard/hazard_filter.py` decision rules into `MobilePipeline.cpp`. | Same hazard classes, .25 confidence threshold, central 30–70% corridor, <1 m near threshold, no-depth bottom/height heuristic, confidence tie ordering, near in-path hazard priority. Other hazard training/experiments remain unchanged. |
| Spatial | Compiled `spatial.cpp`, `database.cpp`, and `companion_bridge.cpp` directly into iOS; added a shared C ABI header. | Team back-projection, ARKit axis signs/world transform, SQLite objects schema, insert/update functions, transaction behavior. No algorithm rewrite. |
| Integration | Ported `integration/pipeline.py` orchestration to C++; replaced subprocesses, temporary JPEGs and HTTP with direct calls. | Native-to-portrait coordinate convention, high-confidence 3×3 median depth with at least 3 samples, measured Euclidean range, personal/category identity separation, vocabulary rejection. Persistent room recall replaces the old 30-second window. Python companion remains usable separately. |

Explicit differences:

- Personal enrollment belongs to this device. Existing Mac enrollments are not copied.
  Encoder identity includes the exported model SHA-256, preventing accidental comparison
  across exports. Re-enrollment is required after changing the encoder.
- Input frames avoid JPEG compression. Exact live detector outputs may therefore differ
  slightly from the former lossy transport path.
- Spatial storage now keeps the latest observation per identity and room on disk.
  A fresh map gets a new room ID; coordinates are reused only after restoring that
  room’s ARWorldMap and reaching normal tracking. The legacy companion is unchanged.
- The C++ hazard port computes only the urgent near/in-path decision consumed by the UI;
  it does not expose the companion's full diagnostic list of medium/far hazards.
- The current model has 15 categories, so keys/bottles/phones cannot be selected yet.
  The separately validated 23-class model remains supported when supplied with its manifest.
- CPU inference with two threads is the initial implementation. Neural Engine/CoreML
  acceleration and physical-device latency/thermal performance have not been established.
- Instance masks are still reconstructed by the unchanged detector. Depth sampling retains
  the companion's box-center approach; it does not claim mask-aware depth accuracy.
- The image encoder is exported, not the text encoder; the live companion did not use text
  encoding, temporal smoothing, or training/evaluation utilities either.

## Build-time setup on another Mac

Requires Xcode, CMake, Python, and the existing validated detector plus manifest under
`perception/models/`. No changes to the source weights are made.

```bash
# From repository root. This Python environment is for exporting only.
python3 -m venv /tmp/sigaida-mobile-export
/tmp/sigaida-mobile-export/bin/pip install torch torchvision open_clip_torch==3.3.0 onnx onnxruntime
/tmp/sigaida-mobile-export/bin/python LowVisionApplication/scripts/export_mobile_encoder.py
python3 LowVisionApplication/scripts/prepare_ipad.py
```

The exporter downloads the team's public checkpoint on the build Mac, checks its
preprocessing configuration, exports a fixed `[1,3,256,256]` float32 input and unit
embedding output, compares ONNX with PyTorch on three images, and writes a hash manifest
and native preprocessing fixture. Export-time assertions must not be disabled with
Python `-O`. The exact tested tool versions are recorded in the generated manifest.

`prepare_ipad.py` verifies the detector manifest with the team's validator, verifies
the encoder hash/contract, downloads pinned native libraries with SHA-256 checks,
stages resources and regenerates the Xcode project. ONNX Runtime 1.30.0 is extracted
from Microsoft's official NuGet package; OpenCV is the official 4.12.0 iOS framework.
The setup does not disable TLS verification. All large generated/downloaded files live
in Git-ignored `ios/Vendor/` and `ios/BlindNavigator/Resources/` directories.

For an Apple Silicon simulator, also run:

```bash
python3 LowVisionApplication/scripts/build_simulator_opencv.py
```

The official OpenCV framework lacks an arm64 simulator slice. This script builds
core/imgproc/PNG decoding from the same pinned source release and packages device and
simulator slices into an XCFramework. The simulator slice is sufficient for camera
pixels and the bundled PNG sample; it intentionally does not include JPEG decoding.
The generator uses the XCFramework when present. Without it, device builds work and
simulator builds are Intel-only. Regeneration resets locally selected signing settings.

Build and test:

```bash
LowVisionApplication/scripts/check.sh
LowVisionApplication/scripts/compile_ios.sh
# Optional arm64 simulator build after the simulator dependency step:
xcodebuild -project LowVisionApplication/ios/BlindNavigator.xcodeproj \
  -scheme BlindNavigator -sdk iphonesimulator -configuration Debug \
  -derivedDataPath /tmp/SIGAIDA-ipad-simulator-arm64 ARCHS=arm64 CODE_SIGNING_ALLOWED=NO build
```

PNG recompression is disabled in Xcode because its CgBI optimized PNGs are not readable
by OpenCV. Model loading verifies both bundled hashes and checks loaded detector labels
against the manifest. No replay or random encoder is substituted when a resource fails.

## Install on your iPad

1. Connect and unlock the iPad. Accept Trust and enable Developer Mode if prompted.
2. Open `LowVisionApplication/ios/BlindNavigator.xcodeproj` in Xcode.
3. Select the **BlindNavigator** target, **Signing & Capabilities**, and your team.
   Add an Apple Account in Xcode Settings if none is available. Keep automatic signing.
4. Choose the iPad as the run destination and press Run. After installation you can
   disconnect the Mac and open **Blind Navigator** from the Home Screen.
5. First use **Test real model on sample photo**. Then leave Demo mode off, choose a
   category, tap **Start finding**, and grant camera access. Hold the iPad in portrait.
6. For a personal item, enter a name, choose its category, start, show exactly one
   candidate, and save 3–5 different enrollment views. A lookalike can be saved explicitly
   using **Save lookalike (not mine)**. Searching never falls back to a generic item match.

A raw unsigned `.app` or `.ipa` is not a downloadable iPad installer. This checkout
produces the build; Xcode signing/provisioning is still required. TestFlight distribution
would be a separate Apple Developer/App Store Connect step, not completed here.

The local device inventory identifies the saved device as an 11-inch iPad Pro
(3rd generation). It was unavailable during development, and no valid local signing
identity was present. The user chose to install later.

## Validation and remaining device checks

- Host CTest: detector contracts, app-result contracts, existing real-model C++/Python
  parity, mobile borrowed-frame validation, native hazard/depth/memory tests, and real
  detector/encoder/enrollment integration tests.
- Native portable pipeline passes AddressSanitizer and UndefinedBehaviorSanitizer.
- Encoder export matches PyTorch on three images with maximum absolute embedding error
  below `6.3e-7` for the generated artifact. Native resizing/channel handling plus ONNX
  matches the Python image fixture with cosine similarity above `.999`.
- Tests cover portrait depth reversal away from the image center, padded depth strides,
  confidence rejection, hazard priority, missing distance, out-of-order frames, session
  expiry/isolation, enrollment persistence, category conflicts, model separation and
  strict lookalike rejection.
- Physical arm64 iOS Release and Apple Silicon simulator Debug builds succeeded.
  The unsigned Release app is approximately 94 MB on this Mac.
- Simulator verification uses `--self-test` to run both bundled neural models and writes
  its result to the app's Documents/self-test.txt. This is camera-free inference, not a
  test of live ARKit depth or performance on physical hardware. The iPad Pro simulator
  returned: “Sample photo: person detected; distance unavailable. Personal encoder verified.”
  The iPad layout was also visually inspected.

Still required on the physical iPad: confirm portrait camera/depth alignment and spoken
left/right; verify no-depth behavior; test VoiceOver, audio and supported haptics; test
Stop/restart/background/tracking loss; measure sustained latency, memory and heat; test
personal items against held-out lookalikes. The existing matching/hazard thresholds are
experimental. A successful sample or build is not validation of navigation safety.

## December 4 device-feedback revision

Routine speech now finishes before a fresh frame can replace it; camera frames are not
queued for later speech. Full guidance remains on screen and Repeat guidance reads it
on demand. Live target/hazard phrases are shortened, numeric jitter does not trigger
new speech, unchanged guidance repeats at most every eight seconds, and new hazards
can interrupt routine speech. Tracking-loss/unavailable explanations cancel old guidance
once per transition, rather than restarting on every AR frame.

The app checks Core Haptics hardware support. On iPad it explains that vibration is not
available and offers sound cues instead (enabled by default on unsupported hardware).
One short tone means a target, three mean a hazard; searching does not produce target
cues. Sound cues and speech can be disabled separately. Test feedback cue lets the user
check output, which follows media volume. Supported iPhones retain actual vibration.

The Foundation-only feedback policy tests exercise routine-speech protection, hazard
priority/cooldown, numeric-jitter suppression, repeat, and reset. Physical speech timing,
VoiceOver interaction, and sound volume still need a follow-up iPad check.

## Persistent memory and saved items (December 6 update)

Reviewed the project Google Doc (including Spatial Navigation Week 4) and refreshed
team branches. `origin/spatial` remains `ee65a33`: projection, object table and
insert/update functions, without an ARWorldMap application lifecycle. The ML store
on `origin/ml/object-rec` already supports multiple named items. Its Python store
is unchanged. `origin/perception/main` advanced to `756bc26` with comments; no new
model or perception behavior was imported for this change.

- **Spatial:** retain the team’s projection, object schema and insert/update code.
  Add latest-location retrieval to `companion_bridge`; use a disk database alongside
  personal_items.db (`personal_items.db.spatial`). Store Unix time for durable age,
  retaining monotonic ARFrame time only for frame ordering. Writes are limited to
  once per second per target. A selected target needs trustworthy LiDAR depth to
  create/update a location; missing depth does not overwrite a valid location.
- **iOS:** archive ARWorldMap with secure coding, together with room name and UUID,
  atomically in Application Support/rooms. Auto-save a named room every 20 seconds
  while mapped; an explicit Save room map button is also provided. Restore the map
  when starting a saved room. Limited/relocalizing tracking blocks processing and
  remembered guidance. Starting a separate map uses a fresh UUID and retains old
  records. A failed map load never silently reuses its coordinates with a fresh origin.
- **Recall:** show latest sightings per room, newest first. Tap a row to select its
  item and room, then Start finding. After relocalization, an unseen target receives
  approximate bearing/range to its latest known position, explicitly marked as old
  evidence. It does not trigger a live target-found cue. Current detections and hazards
  take precedence. If the newest sighting is in another room, do not guide toward an
  older record in the active room. This is a recency-based search suggestion, not a
  learned movement predictor, route planner or obstacle-avoiding navigation system.
- **Personal recognition:** add saved-item queries and selectable UI rows showing
  category, positive-view count and lookalike count. Counts refer to the current
  encoder; older enrollments remain visible but show that re-enrollment is needed.
  Refresh at startup and after enrollment. Matching and enrollment algorithms are unchanged.

### Try on iPad

1. Select New room and enter a name before starting. Select an enrolled item (or
   category), start, and slowly scan the surroundings. Keep the target visible with
   depth available; wait for Room saved or tap Save room map once mapping is ready.
2. Stop, close/reopen the app, select the saved room and item, then start near the
   familiar surroundings. Wait for normal tracking. If relocalization stalls, stop
   or start a separate map; old room data stays available.
3. Turn away from the target. Recall should describe its last known location; turn
   back to confirm with a fresh detection. Move the item and observe it again to
   replace its previous position. Try another room to verify separate records.

General categories retain one candidate per room, not separate identities for every
chair. Personal memory updates when that named item is selected and recognized.
Room maps can fail to relocalize after environmental/lighting changes. Rows without
a saved/restorable map remain visible but cannot provide cross-session coordinates.
No frequency model or full trajectory history is implemented. Data survives normal
reinstalls of the same app but is removed if the app is deleted.

Validation: seven native CTests passed, including disk reopen/clock reset,
pose-relative bearing, room isolation/newest-room selection, and multiple personal
item counts across reopen/model changes. Release iphoneos build passed with signing
disabled. Physical ARWorldMap relocalization remains an iPad acceptance check.

References: [team document](https://docs.google.com/document/d/1x9dq6CDGa8zLRoPmHi6Z-89IfrgJ4jjhBh1WBJR0trI/edit),
[Apple session restoration](https://developer.apple.com/documentation/arkit/managing-session-life-cycle-and-tracking-quality).

## Connected rooms, doorways and approach warnings

The saved-map picker now represents a shared mapping area (for example, Home).
Within it, `NavigationMemory.swift` stores named room positions and user-recorded
connections in `<map UUID>.routes`. It never compares coordinates from independently
created maps. Old separate room maps remain usable, but do not magically acquire
relative transforms: map the connected rooms in one continuous session.

To teach a route, start the Home map, enter Dining room and mark its position.
Stand at that position and tap Record connection. Walk toward the kitchen, marking
each doorway/opening while standing at its threshold. Enter Kitchen as the destination
name and finish there. This adds its position and a bidirectional connection. Continue
with other rooms without restarting tracking; save the expanded map. Tracking loss
or a large position jump cancels an unfinished recording. The app shows measured
horizontal distance along each recorded path, not straight-line wall-crossing distance.
Routes are intended for rooms on the same floor; this is not staircase navigation.

The native detector now exposes calibrated world positions for measured door candidates
and the selected recognized target. A detected door is not classified as open/closed.
User-confirmed doorways are retained in the path, and live door detections corroborate
a nearby doorway waypoint during recall. The app does not assume an unrecognized or
closed door is a traversable exit.

Personal/category sightings are associated with the nearest named room position within
4 m. Observation counts are capped at one per minute per item to avoid video-frame vote
inflation. When the selected item is not visible, the most-observed room is suggested
(ties use recency). Dijkstra selects recorded connections, including multi-hop paths;
waypoints advance with proximity. Deviating more than 2 m from the next waypoint pauses
route guidance. On arriving, native item-location recall resumes. These are approximate
frequency-based suggestions, not probabilities or guarantees. Only selected, recognized
items with trustworthy depth contribute observations; room assignment is approximate
near boundaries. Room-map restoration on physical hardware still needs acceptance testing.

Obstacle announcements now require positive camera translation toward a depth-measured,
nearby, in-path hazard (closing speed >0.15 m/s). Stationary poses, pure rotations,
retreating, stale pose baselines, tracking resets, and implausible pose jumps do not
qualify. Without trustworthy depth, a movement-toward-object warning is not emitted.
This measures device movement, so moving the iPad itself can qualify even without walking.
The original hazard classes and priority over target/route guidance remain in place.

### Missing household objects: verified artifact mismatch

The bundled detector and installed source ONNX have identical SHA-256:
`39c5a5daefd4a301193b7701f38f90c3f0b7f1ff3a07d36009b1af0ba58b051c`.
Their manifest has 15 labels, including door but excluding water bottle. The perception
branch's `model-prep/model_config.py` defines 23 labels: the original 15 plus water bottle,
phone, keys, wallet, mug, eyeglasses, shoes and umbrella. The expanded configuration is
present, but its exported/validated ONNX artifact is not installed. No labels were lost
in merging the app. The picker displays the actual loaded model vocabulary; personal
recognition cannot recover an object category the detector never proposes. Shipping
those categories requires exporting/obtaining and validating the 23-label model and
matching manifest, then staging them into the app. This update does not pretend that
changing UI labels changes the neural model.

Validation adds stationary/approach/retreat/rotation/stale-pose/recovery cases, measured
door availability, and Swift tests for weighted multi-hop/reverse paths, doorway retention,
frequency counting, persistence and disconnected maps. Native CTests, feedback policy,
room-navigation checks and unsigned Release iphoneos compilation are the automated gate.

## World-coordinate guidance and expanded detector (current behavior)

This section supersedes the manual room-connection workflow above. There are no room
nodes or recorded walking routes in the current navigation UI. A named environment
(e.g. Home) is still necessary to save/restore one common ARWorldMap coordinate origin.
The old `.routes` records are no longer consumed. Existing map archives and native
last-seen locations remain usable.

The app enables vertical plane detection. Observed ARPlaneAnchor boundaries with at
least 1.2 m height and 0.7 m horizontal span become bounded vertical obstacles in
`<map UUID>.worldnav`; it does not invent an infinite wall from a detected door.
Object observations are clustered within 0.75 m and ranked by observation count, with
recency breaking ties and at most one count per minute per selected item. Coordinates
from native last-seen records are the fallback for an item with no cluster history.
No coordinate from a different environment map is used for directional guidance.

Navigation starts with the line from the current pose to the predicted object position.
If no mapped wall intersects that line, it gives direct bearing/range. If a wall blocks
it, it chooses a stable door candidate on that wall whose approach is not blocked by
another known wall. It guides to the near side, then the far side, and returns to direct
object guidance when that line is no longer blocked. If another wall blocks the new line,
the same logic runs again. If no usable door is known, it asks the user to pause and scan;
it does not invent a path through a wall. This is a local detour planner, not a complete
building-wide shortest-path solver or a traversability guarantee. Geometry covers
observed surfaces only; unmapped walls can still exist. Horizontal navigation is intended
for one floor, and plane estimates can include other large vertical surfaces.

Door candidates are collected without a button or a recorded walk. The native detector
samples high-confidence depth near both sides of a door box (center depth may see through
an opening), checks their consistency, and estimates width. The app associates a candidate
with a nearby observed wall and requires at least three observations over 0.6 seconds.
Candidates without matching wall evidence remain unavailable for detours. Doors are not
classified as open/closed; guidance explicitly requires checking the opening before
passing. Door detection can miss an opening, and thin jambs or low depth confidence can
prevent automatic storage. Stopping/saving persists learned door/wall coordinates with
the environment; restoring waits for normal AR tracking.

### Clear memory controls

Stop capture first. Each destructive button has a confirmation dialog:

- **Clear personal items** transactionally deletes all positive/negative enrollment
  embeddings and item records, removes their native last-seen locations, and clears
  personal observation clusters in all environment files. Maps, doors, walls and generic
  category locations remain. Retired `.routes` files containing personal names are removed.
- **Clear spatial memory** deletes all native object locations and environment map,
  `.worldnav` and retired `.routes` files. Personal enrollment records remain usable.

Operations run on the serial native worker, cannot overlap capture/map saving, and report
I/O failures rather than claiming a successful wipe. No device data was cleared during
implementation; the buttons operate only when chosen in the installed app.

### Generated 23-category artifact

The team scripts were run on this Mac using their pinned Ultralytics 8.4.189, Torch 2.14.1,
ONNX 1.23.2 and CLIP commit. The official Ultralytics v8.4.0 detector checkpoint and
`mobileclip2_b.ts` encoder were downloaded into the ignored export directory.

- Export: `perception/build/model-23-ipad/yoloe-26n-seg.onnx` and matching manifest.
- Staged app model: `LowVisionApplication/ios/BlindNavigator/Resources/yoloe-26n-seg.onnx`.
- SHA-256: `3d8384d1fa6de0fc6673fa732a22ac8db7a0f456d3aa7f6b17225b7a87df96c8`.
- Original 15-class `perception/models/` baseline retained; previous bundled files also
  backed up under `perception/build/detector-backups/`.
- Added categories: water bottle, phone, keys, wallet, mug, eyeglasses, shoes, umbrella.
- `stage_detector.py` validates the model/manifest and preserves the previous bundle;
  `prepare_ipad.py` now preserves a detector already staged for the app.

Reproduce with a model-prep Python environment and those checkpoint/encoder inputs:

```bash
python perception/model-prep/prepare_yoloe.py --models-dir perception/build/model-23-ipad
python perception/model-prep/export_yoloe.py --models-dir perception/build/model-23-ipad
python perception/model-prep/inspect_onnx.py --models-dir perception/build/model-23-ipad
python LowVisionApplication/scripts/stage_detector.py perception/build/model-23-ipad/yoloe-26n-seg.onnx
```

The model passed graph/metadata/hash inspection, PyTorch/ONNX sample detection parity,
C++/Python parity on original/portrait/landscape images, seven model-prep tests, and
native mobile detector/encoder tests. This validates export/integration, not household
recognition accuracy. The team's `perception/docs/expanded-vocabulary.md` records weak
water-bottle recall and confusion with other containers in their small evaluation; this
export uses the same prompts and does not claim to have fixed those shortcomings.

Current automated navigation checks cover direct travel, wall intersections, unstable
versus stable doors, doorway crossing and return to direct guidance, blocked detours,
persistent observation counts and clearing. Native tests verify spatial/personal clearing
across reopen and unchanged enrollment after spatial-only clearing. Physical ARKit wall
mapping, doorway localization and real-home guidance still require iPad acceptance tests.

The packaged 23-class detector also passed the app's `--self-test` on the arm64 iPad
simulator using the bundled iOS ONNX Runtime: “Sample photo: person detected; distance
unavailable. Personal encoder verified.” The simulator's bundled model/manifest hashes
matched and its vocabulary contained 23 classes. Release iphoneos compilation passed
with signing disabled; no app installation or memory clearing was performed on the
physical iPad.


### Cross-room recall handoff correction

The old “another room / Check Remembered locations” message actually meant another
AR coordinate-map ID, not a detected room boundary. The app now restores its last saved
environment by default (or its sole saved map), rather than opening a fresh coordinate
space every launch. New maps receive a default name so automatic map saving can run even
without entering a label. Explicitly starting a separate environment still creates a new
origin. A target known only in another saved map gets a Restore target's map action;
normal tracking/relocalization must succeed before directions from that map are valid.

Native recall now returns aligned target coordinates directly to navigation, without
waiting for the saved-items list refresh. A newer sighting in an unrelated map does not
hide an older, usable sighting in the current map. There is no distance cutoff for recall.
Guidance retains the target's straight-line horizontal bearing/distance while explaining
wall blocking or the next doorway step. Doorway distance and target distance are distinct.
Existing separately recorded maps are not automatically registered to each other; retain
one environment map as you move through the connected rooms of the house.

Regression cases cover a target 20 m away, a doorway detour from a distant camera position,
newer unaligned sightings alongside usable aligned sightings, and withholding coordinates
when only an unaligned map has an observation.


### Nearby-first search and stalled restoration recovery (previous search policy)

Nearby recall defaults to 5 m horizontal range, adjustable from 2–15 m in the app.
Candidate coordinates are ranked by observation count then recency, but candidates
outside that range or on a substantially different height level are skipped. The
aligned native last-seen location is included as a fallback candidate. If an area has
no known usable route, it is skipped rather than requiring a surroundings scan.
Existing mapped obstacles and doorway detours remain respected when available.

When the user reaches within 1 m of a candidate and the target is not detected for
10 seconds, the search advances to another candidate. “Not here — try next area”
advances immediately; “Retry nearby areas” resets exclusions. These exclusions last
only for the current search, do not delete observations, and are reset on a live target
recognition. Failure to detect an item is not proof of its absence. If no eligible area
remains, the app says the object is probably not nearby and continues live detection.
There is no dedicated surroundings-scanning phase or instruction to scan for a wall.

Saved-map restoration now times out after 12 seconds without normal tracking. A timer
on the main queue performs a single automatic fresh-world reset per search (never an
endless reset loop). Users can also select Skip alignment — resume live finding, or
Restart live tracking. Reset cancels old-frame delivery using the generation token,
clears movement baselines, starts a new map ID with no initialWorldMap, and retains
old maps/observations on disk. The reset session does not automatically overwrite the
last good saved environment. Old coordinates are unavailable for directions until
successfully aligned; fresh live detections and new-session memories become available
once tracking initializes. Poor lighting or missing camera features can still prevent
normal ARKit tracking; a reset cannot guarantee tracking quality.

Implementation follows Apple's documented escape from indefinite relocalization:
https://developer.apple.com/documentation/arkit/managing-session-life-cycle-and-tracking-quality

Tests cover far-first ranking, next-area selection, arrival timeout, exhausted areas,
retry/reset, aligned fallback, restoration deadlines, success cancellation and prevention
of repeated automatic resets. Seven native CTests, Swift navigation/feedback tests and
Release iphoneos compilation pass. Hardware relocalization remains an iPad check.


### Camera preview and personal enrollment repair (December 7)

The live preview is now near the top of the form, full row width, with height derived
from the native camera image aspect ratio after portrait rotation. This replaces the
200-point-high strip, which cropped much of the portrait image. Enrollment controls,
positive-view count and a persistent capture-status message appear beside the preview.

The former Save action was a one-frame flag consumed before processing. If that frame
contained no detector candidate or multiple candidates, no embedding was saved; the next
normal frame looked up the nonexistent item and could immediately overwrite feedback.
A pre-tap normal frame could likewise overwrite the capture prompt. A completed save's
message could also be dropped if tracking changed before the result reached the UI.

Enrollment now has explicit native `readyToEnroll`, `enrollmentPending`, and `enrolled`
results. Unknown items in recognition mode produce enrollment instructions. A positive
save request retries subsequent frames until exactly one candidate is available, an
explicit failure occurs, or 20 seconds expires. A request token prevents old normal
frames or a previous capture from overwriting the current capture status. Each successful
request appends one embedding, refreshes saved counts and stops retrying. Durable success
is processed before checking the latest tracking/generation state, so a completed save
is reflected in the list even if capture stopped meanwhile. Errors and timeouts stay
visible in the enrollment section. Lookalike enrollment requires a positive saved view.
The app still needs the detector to recognize the selected category; it does not silently
save the whole scene when the requested object is missed.

Validation: seven existing CTests and Swift checks passed; an added real-model regression
checks new-item readiness, blank-frame enrollment remaining pending with no created row,
subsequent successful enrollment, a second saved view, and personalized recognition.
The unsigned Release iphoneos build passed. Live image capture/framing still requires an
iPad test; no installation or changes to existing iPad enrollments were performed here.


### Personal recall versus generic room search (previous wall-coverage policy)

Only enrolled personal-item names identify remembered objects. The native mobile
pipeline writes and reads object-location records only for personal searches. Generic
live detections still provide bearing and measured distance, but never return a recalled
target coordinate. Legacy category records in SQLite are ignored and hidden; old category
observations in world-memory files are filtered on load. Walls and doorways remain shared
environment geometry, not category-object memory.

Personal searches rank aligned saved positions by frequency and recency, head directly
toward the selected position, and use stable door waypoints when a mapped wall blocks
that line. After crossing, direct guidance resumes. The previous adjustable 5 m radius
has been removed; same-level remembered locations can be approached across rooms.
Unaligned maps still require restoration, and blocked/unusable candidates are skipped.
The existing ten-second arrival check and manual next-location control remain.

Generic searches instead maintain temporary room coverage. A vertical boundary is checked
only when the camera is 0.35–0.8 m away (nominal viewing position 0.61 m / two feet),
faces it within 30 degrees horizontally, and holds that view for one second of recent
search results. Tracking interruptions or non-search results break that dwell. The UI
shows checked/observed wall counts and provides a restart-current-room-search button.
The current boundary uses the nearest mapped wall along 32 horizontal rays from the
room's search origin, up to 15 m. Exit guidance requires all rays to meet a boundary,
at least three boundary surfaces, and all those surfaces to be checked. A partial map
cannot trigger a completed-room claim. Stable reachable doors on that boundary are
then considered, avoiding the entrance just used. Actual doorway crossing resets
coverage for the next area, including when the user chooses to leave early.

This is an observed-geometry heuristic, not proof that every physical wall or item was
seen. Large vertical furniture can resemble walls; gaps or incomplete ARKit planes may
prevent enclosure. One wall-facing view does not guarantee exhaustive visual coverage.
Door detections do not establish whether an opening is clear. These behaviors need
physical iPad testing, especially wall extent updates and room transitions. Automated
checks cover category storage exclusion, personal recall, camera-facing dwell, incomplete
boundaries, complete-room exits and crossing resets; the detector model is unchanged.


### Continuous alignment, camera sweeps and wall warnings (current)

Saved-map restoration no longer times out after 12 seconds. The selected ARWorldMap
stays attached to the active ARSession so ARKit can continue relocalizing as familiar
views appear. The detector and personal encoder keep processing current camera images
while tracking is limited. This is concurrent live recognition and ARKit restoration
in the same session, not a second camera session or an OS background task. It attempts
the selected environment map, not every stored map simultaneously.

During limited tracking, image-only results can identify the target and its left/center/
right position in the camera view. They cannot read/write object locations, report
world-space distances, emit door coordinates, or guide toward remembered positions.
Spatial guidance resumes automatically on normal tracking, only for a missing target;
a live match continues to take priority. Results spanning a tracking-state change are
discarded. The user can explicitly abandon restoration and start a fresh map. Camera
unavailability, interruptions, and session failure still pause or stop the search.
Apple's restoration state contract:
https://developer.apple.com/documentation/arkit/managing-session-life-cycle-and-tracking-quality

Generic search no longer asks anyone to approach walls. A RoomSweep accumulates
camera-facing time in eight horizontal heading sectors: at least one second in each
and twelve seconds overall. Looking down, quick spins, gaps longer than one second,
and paused tracking/inference do not contribute dwell. Once that broad sweep completes,
the app can suggest a stable reachable doorway; incomplete wall enclosure alone no
longer prevents trying a measured exit. Door crossing or a new search resets coverage.
The app describes this as a camera sweep, never proof the entire room is empty.

Aligned mapped surfaces produce priority wall-proximity warnings when approached
within 0.9 m at more than 0.1 m/s, or when already within 0.45 m even while stationary.
Retreating suppresses warnings. Distances are to finite wall segments, with a short
motion baseline to reduce frame-to-frame jitter. Tracking loss clears the baseline
and suppresses geometry warnings until alignment/tracking recovers. The warnings use
the existing speech/cue cooldown and override ordinary search/navigation messages.
They are based on device position and mapped surfaces; missing geometry or holding
the device away from the body limits their coverage. No doorway is assumed open.

Validation: the native tests exercise image-only recognition (including a real personal
encoder match) without spatial reads/writes, and restoration to aligned recall. Swift
tests exercise stationary camera-sweep coverage, insufficient scans, tracking pauses,
door transitions, wall approach/retreat and extreme proximity. Device-specific ARKit
relocalization, geometry quality and actual user movement still need iPad testing.

## Imported UI branch notes (historical, before integration)

### Accessibility, Siri and speech (branch `accessibility/blind-friendly`, December 7)

Swift UI layer only. The detector, personal recognition, hazard rules, spatial memory and
navigation logic are unchanged, and no native (C++/Objective-C++) file was edited.

- **Main screen:** guidance, the object to find and one large Start/Stop button come first,
  so VoiceOver reaches them in three swipes. Contextual actions (repeat, try next area,
  save a view, skip alignment) appear below only when they apply. Personal items, places
  and memory, speech settings, Siri help and testing/diagnostics moved one level down.
  Text uses Dynamic Type styles; the Start/Stop fills keep white text above 7:1 contrast.
- **VoiceOver:** Magic Tap (two-finger double-tap) starts or stops finding; rows read as
  one element with a selected state; headings, labels and hints were added. Choosing an
  object is a searchable list (personal items first) instead of a picker.
- **Siri and Shortcuts (App Intents, `SiriIntents.swift`):** "Find \<object\> with Blind
  Navigator", "Start", "Stop", "What does Blind Navigator see?". Objects are the bundled
  manifest's categories plus enrolled personal names, cached in UserDefaults so Siri never
  loads the models. Requests wait until the models are ready and the app is active. No Siri
  entitlement is used, so free provisioning works; the actions are also available to the
  Action button and Shortcuts.
- **Speech:** speaking speed (five steps), meters or feet (locale default; whole feet,
  wording only), Test voice, and a voice-prompt audio session that lowers other audio while
  guidance plays and restores it afterwards. Enrollment results are always spoken.
- **Proximity cues:** while the target is in view, a short tone and/or vibration repeats
  faster as distance shrinks (0.15–1.2 s; constant 0.8 s without depth). The tone is panned
  using the same left/ahead/right thirds as the spoken guidance and is higher when ahead.
  A hazard silences it for 2 s. Off restores one cue per announcement.
- **Session behavior:** the screen no longer auto-locks while finding. Only moving to the
  background stops the camera; Siri, Control Center and notifications (inactive) no longer
  end a search. Settings and the last chosen object persist across launches.

Validation: Debug iphoneos build with the App Intents metadata (4 intents, 4 App Shortcuts,
1 entity) and zero warnings; Swift feedback/units/proximity, navigation-memory and new
object-name tests pass. The app launched on an iPhone 15 Pro Max and the main screen was
inspected by screenshot. Not yet tested on hardware: Siri phrase recognition, VoiceOver
reading order, proximity tone panning and timing, audio ducking, and Action button setup.

### Describe mode, shorter speech and automatic memory (December 7, later)

This change edits native code, unlike the accessibility pass above.

- **Why a target was needed:** it never was for detection. The detector already scores
  all loaded categories in every frame; `MobilePipeline` returned only the selected target
  (plus hazards) and stored only that target's location. Personal items still need a
  selection, because recognition compares crops against one item's saved views.
- **Native:** `Result.scene` lists every detection at the existing 0.25 threshold with the
  same left/ahead/right thirds and depth sampling as target guidance, nearest measured
  first. An empty target with no personal item is now a valid "describe" request: hazards
  keep priority, no target guidance is produced. Each object type with trustworthy depth
  and confidence of at least 0.4 is stored automatically as `category:<name>` (latest
  position per map, at most one write per type every 2 s). People and cars are never stored.
  The frame-contract test's empty-target expectation changed from invalid to valid.
- **Describe mode (default):** the app says what is in view without choosing anything.
  An object type is spoken once it appears in two results, then again only if it changes
  side or distance band (under 1.5 m, 1.5–3 m, farther) and 8 s have passed; up to two
  types per phrase, straight ahead first. "Describe now" reads everything in view.
  "Announce new objects" can be turned off to hear only hazards and on-request summaries.
  Find mode keeps the existing target, route and proximity behavior.
- **Speech:** one gate for all speech (`Narration.swift`). Routine phrases never interrupt
  and need 1.2 s of silence after the previous one, or they are dropped rather than queued.
  Only hazards and things the user asked for interrupt. Tracking problems and pauses are
  spoken only if they last 2 s, and not again for 15 s; they no longer cut speech off
  mid-sentence. Phrases are short ("Chair ahead, 2 meters.", "Caution, chair ahead.");
  the screen keeps the detailed text.
- **Siri:** "Describe my surroundings / What's in front of me with Blind Navigator".
  Pending Siri requests also retry when UIKit reports the app active.

Validation: native pipeline tests (new: scene order, directions, distances, automatic
memory rules and throttling, no-depth behavior, hazard priority while describing, clearing)
pass, also under AddressSanitizer/UBSan, compiled on the Mac with SQLite only. The
backend/model CTests need host OpenCV and ONNX Runtime and were not run here. Swift
speech/narration, navigation and name tests pass; the Debug iPhone build has no warnings
in changed files. On the iPhone 15 Pro Max, Describe mode started from the
`--start-describing` launch argument; live detections and speech were not yet observed.


## Accessible UI integration on `codex/ipad-on-device` (current)

Merged `origin/new-UI` (ee5a4cd) into the on-device branch. The accessible main screen,
Describe/Find modes, searchable personal-first object picker, Magic Tap, settings,
short speech, directional proximity cues, and Siri/App Shortcuts are retained. The
current recognition model artifacts and matching rules are unchanged.

Integration corrections preserve the newer functionality:

- Describe returns live scene detections but does not save category locations. Only
  recognized personal items write object history; generic search still uses camera-sweep
  coverage and measured doorways. The old search-radius control was removed from Places.
- Find and Describe both continue image-only recognition during persistent ARWorldMap
  relocalization. They expose no unaligned distances/world coordinates, and do not restore
  the old 12-second timeout. Known personal locations guide only after normal tracking.
- Enrollment requests remain pending until saved, failed or timed out; the screen shows
  saved-view counts and persistent capture status. Capture buttons disable while pending,
  and lookalike capture requires a positive view. A new-item selection explicitly switches
  to Find mode before the user returns to the main screen.
- The expanded camera preview keeps its image aspect ratio. New generic-room controls
  replace personal-location controls for generic targets. Camera sweeps require no approach
  to walls. Wall warnings retain priority in both modes, including Repeat and Siri status.
- The existing signing team and bundle identifier remain set in the Xcode project.

Evaluation: the design provides larger targets and clearer task grouping than the former
long Form. Dynamic Type, selected traits, combined row labels and VoiceOver Magic Tap
are present in code. Read-only map restoration and native model behavior were reviewed
alongside the UI; the imported category-memory and timeout descriptions above are history,
not the merged behavior. Screenshot review covers the iPad main screen at standard and
maximum accessibility text sizes; menu icon widths now scale with the text to avoid
overlapping their labels. This does not establish actual VoiceOver usability;
physical iPad testing of reading order, Siri phrases, audio, and camera/depth remains needed.

Validation: all seven CTests (including real models), Swift speech/narration, object-name
and navigation-memory suites pass. Release iphoneos and arm64 Debug simulator builds
succeed. The simulator launches with 23 object types and its bundled real detector/encoder
self-test reports a person detected and the personal encoder verified. No physical iPad
installation or remote push is part of this merge.
