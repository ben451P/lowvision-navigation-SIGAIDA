# iOS / Accessibility Interface — integration plan

## Our responsibility

The iOS team provides the camera and ARKit information that the other teams need to run their pipelines, then presents their returned guidance through text, speech, and vibration. We own capture, app/session lifecycle, the Swift-to-C++ handoff, and accessible user interaction.

We do not implement the other teams' image preprocessing, detection, personalization, coordinate transformations, object localization, spatial mapping, distance/bearing calculations, navigation decisions, or hazard classification. ARKit supplies camera tracking and optional depth; our app forwards those outputs without implementing an additional geometry pipeline.

This boundary follows the **General Role Breakdown**, **Spatial Navigation / What we need from ARKit**, and **Project Stack** sections of the [team document](https://docs.google.com/document/d/1x9dq6CDGa8zLRoPmHi6Z-89IfrgJ4jjhBh1WBJR0trI/edit), reviewed November 3, 2026.

## Information we supply

The following fields come from the same accepted ARFrame, so the camera image and its geometry remain associated.

| Team document requirement | ARKit source | C++ field supplied by iOS |
| --- | --- | --- |
| Camera image | `frame.capturedImage` | `y`, `cbcr`, `pixelFormat`, with each plane's dimensions and byte stride |
| Camera pose | `frame.camera.transform` | `cameraToWorld`: unchanged matrix values copied into a 16-float array |
| Camera intrinsics | `frame.camera.intrinsics` | `intrinsics`: unchanged matrix values copied into a 9-float array |
| Image resolution | Captured image dimensions (camera resolution also shown in diagnostics) | `y.width`, `y.height`: native image width/height |
| Depth map, when available | `frame.sceneDepth?.depthMap` | `depth`: Float32 buffer in meters, with dimensions/stride |
| Depth confidence, when available | `frame.sceneDepth?.confidenceMap` | `confidence`: UInt8 buffer, with dimensions/stride |
| Timestamp | `frame.timestamp` | `timestamp`: monotonic seconds |
| Tracking quality | `frame.camera.trackingState` | Current app forwards only normal-tracking frames; `trackingNormal` is true for submitted frames |

We also supply the user's target text, a session UUID, and an increasing submitted-frame ID. These are app metadata, not ARKit measurements. The pose matrix includes orientation; iOS does not calculate a target bearing from it.

Depth and confidence are optional. Without supported scene depth, their pointers are null and the other inputs remain available. The spatial team owns any alternative distance method. This covers the inputs explicitly requested in the current document, not every possible future model requirement or every ARKit API. Raycasting, planes, meshes, world-map persistence, and additional metadata can be discussed if the consuming teams request them.

## Handoff mechanism

ARKit → Swift capture → Objective-C++ bridge → `navigator::Frame` → team-owned C++ pipeline → `navigator::Result` → accessible iOS feedback.

The project document prefers an on-device C++ runtime. The handoff is a local function call inside the iPhone app, not an upload to a laptop or server. The entry point is `Backend::process(const Frame&, const std::string& target)` in `ios/BlindNavigator/Backend/NavigatorBackend.cpp`. It currently checks the input structure and returns “Backend not connected.” The team's pipeline implementation or iOS-compatible library will be called at that boundary.

The bridge only packages data: it locks pixel buffers for safe reading, describes their memory layout, and copies matrix elements into C++ arrays. Copying matrix values is not applying a coordinate transformation. It does not rotate/resize images, convert colors, scale intrinsics, sample depth for an object, or transform detections into world positions.

## Ownership after the handoff

| Team | Owns |
| --- | --- |
| iOS | Camera/ARKit capture, permission and session handling, buffer handoff, target entry, diagnostics, VoiceOver, speech and vibration presentation |
| Perception / C++ | Image preprocessing, model inference, detection/tracking, model postprocessing and detection output definitions |
| Spatial mapping / navigation | Using intrinsics/depth/pose, all coordinate transformations and localization, distance/bearing, remembered locations and navigation decisions |
| Personalization / ML | Personal-item recognition, enrollment requirements, embeddings, matching and related storage |
| Hazard detection | Hazard logic, classification and evaluation; guidance priority agreed with the consuming interface |

The backend teams agree the connections between their modules and return the guidance they want presented. The single iOS entry point does not prescribe their internal pipeline order or algorithms.

## Return path to the interface

The current draft `Result` has a status, a short user-facing message, and an optional distance (`-1` means unknown). The backend provides the direction/message and distance; iOS does not derive them. iOS uses that returned information for speech and simple haptic patterns. The result shape is open to agreement with the teams; structured direction or object IDs can be added when needed.

Demo mode is separate: it uses clearly labeled scripted examples with the camera off to test interface feedback. Its sample directions and distances are not live measurements and are never sent to the teams as ARKit inputs.

## iOS delivery rules and limitations

- Read-only image/depth pointers are valid only during the synchronous `process` call. Consumers must copy data if they need it afterward.
- Images remain in native sensor orientation and format. Matrix arrays are column-major. Plane row strides are bytes. See the frame contract for exact layout.
- The app submits at most five frames per second and keeps one processing call in flight. It drops intervening frames, including all limited/unavailable-tracking frames. These are current capture policies to agree with the teams, not algorithmic requirements.
- Every Start creates a new session ID and ARKit coordinate origin. iOS supplies the identity; the spatial team owns how its state responds to that change.
- iOS suppresses old-session/stale guidance and stops capture on interruption/backgrounding. This is interface lifecycle handling, not object tracking or navigation.

## Integration steps

1. **Confirm the inputs with each team.** Share `NavigatorBackend.hpp` and `FRAME_CONTRACT.md`. Ask them to confirm formats, required fields, capture cadence, and tracking policy. If information is missing, extend the data handoff without implementing their algorithms.
2. **Obtain their callable interface and build artifacts.** The C++ team supplies its function signatures, source or iOS-compatible library, dependencies, and assets. Python experiments need an agreed deployment route; they do not automatically run inside this app.
3. **Wire the call and returned guidance.** Connect the team's entry point inside `Backend::process` and map its output to `Result`. Keep model preprocessing and all transformations inside the owning modules.
4. **Verify delivery on a real iPhone.** Together confirm that their entry point receives images and matching geometry, including a missing-depth case. Check dimensions, strides, timestamps and session identity. The backend teams validate their own numerical transformations and pipeline outputs.
5. **Verify feedback.** Feed team-produced results into the UI and check speech, haptics, VoiceOver, Stop, interruption and stale-result handling. No model accuracy or navigation correctness claim follows from passing an iOS handoff test.

## Current status

The capture bridge and presentation code are implemented and pass direct iOS compile/link checks; the native input-contract tests passed. Other teams' modules are not connected. Physical-device delivery and accessibility/haptic behavior remain to be verified. After Xcode's supporting components were repaired, the user's November 3 project-list command succeeded; a full packaged build/run still needs verification.
