# Draft v1 frame contract

Source of truth: `ios/BlindNavigator/Backend/NavigatorBackend.hpp`. This is an in-process C++ interface, not a serialized network protocol or stable binary ABI. Build all consumers with compatible C++ toolchains; wrap in a C ABI later if distributing incompatible binaries.

## Ownership and scheduling

`NavigatorModel` receives ARSession callbacks on the main queue. It retains at most one submitted ARFrame while a serial worker calls `NavigatorBridge`. New frames are skipped while the worker is busy; submission is capped at 5 Hz. This bounds retained camera buffers and prevents an inference backlog.

The bridge locks image, depth, and confidence pixel buffers read-only using RAII, then unlocks them when `process` returns. Every `Plane.data` pointer is borrowed. The C++ backend must finish reading it before returning. If a future backend queues asynchronous work, it must first copy the required data into owned memory. Never store these raw pointers in tracking/map state. Never assume rows are contiguous without padding.

Calls are serial. The bridge/backend instance persists across Start/Stop, so future stateful backend code must clear or partition state whenever `sessionID` changes. Stopping cannot forcibly cancel an executing synchronous C++ function, but its eventual result is discarded. A hung backend blocks future submissions, not the UI; actual cancellation requires a cooperative backend API.

## Input fields

| Field | Meaning |
| --- | --- |
| sessionID | UUID for this ARKit world coordinate session; changes on every Start |
| frameID | Increasing submitted-frame sequence, starting at 1 within a session; not every camera frame |
| timestamp | ARFrame timestamp in monotonic seconds; not Unix time |
| y / cbcr | Native unrotated NV12 planes; width/height are plane dimensions, bytesPerRow is bytes |
| pixelFormat | CoreVideo FourCC: 420f (full range) or 420v (video range); bridge rejects other formats |
| cameraToWorld | 16 floats, column-major, `array[column * 4 + row]`; meters |
| intrinsics | 9 floats, column-major, in native image pixel coordinates; copied element by element to remove SIMD padding |
| depth | Optional Float32 depth in meters, its own width/height/byte stride |
| confidence | Optional UInt8 values 0=low, 1=medium, 2=high, aligned to depth resolution |
| trackingNormal | ARKit tracking state; current iOS gate submits only normal-tracking frames |

Image dimensions come from the actual captured image planes; diagnostics also show ARCamera.imageResolution. The backend should use plane dimensions for image indexing. Native buffers are not rotated to match the portrait UI. The ARSCNView preview handles its own display transformation and is not a source of detection coordinates. No bounding-box overlay is implemented.

The perception team must specify color conversion, channel order, normalization, resize/letterbox, and orientation preprocessing. The current bridge exposes range via pixelFormat but does not copy color-matrix/transfer-function metadata. If the perception team requires that metadata, iOS should extend the handoff to carry it; the perception team still owns the conversion itself.

## Ownership boundary

This contract describes data delivery, not the backend teams' transformation algorithms. The iOS bridge does not convert detections to 3D, apply the pose matrix to points, scale intrinsics, select object depth, compute target distance/bearing, or maintain a spatial map. It forwards the matrices and buffers supplied by ARKit. Matrix element copying only changes the memory representation from Apple's SIMD types to compact C++ arrays; the values are unchanged.

The perception and spatial teams own model preprocessing, detection coordinate conventions, image/depth alignment, coordinate conversions and validation of their results. They should agree any additional metadata needed with iOS. The native buffer orientation, units, dimensions, matrix layout and lifetime documented here describe the input they receive; they do not prescribe how those teams implement their pipelines.

The pose is in ARKit's gravity-aligned session-local world frame. It is not a persistent room, geographic, or GPS frame. The session ID communicates that boundary; room alignment and persistent mapping belong to the spatial team.

## Output fields

`Result.status`: unavailable, searching, found, hazard, invalidFrame.

`Result.message`: short, user-facing guidance; includes direction when available. Backend must prioritize hazard output over ordinary target guidance. This prototype has one guidance channel.

`Result.distanceMeters`: finite nonnegative estimate, or -1 for unknown. iOS checks finiteness and sign before using it for haptic intensity. No fabricated distance in live mode. Direction uses speech; a single phone actuator does not identify physical left/right.

The synchronous return is implicitly associated with the submitted `(sessionID, frameID)` captured by Swift. iOS rejects returns after Stop/restart, returns older than two seconds, and guidance while the latest tracking state is not normal. A watchdog invalidates guidance if no fresh output arrives and stops capture if frames cease for two seconds. This is prototype freshness handling, not validated real-time navigation latency.

## Sources

- [Project documentation](https://docs.google.com/document/d/1x9dq6CDGa8zLRoPmHi6Z-89IfrgJ4jjhBh1WBJR0trI/edit): roles, on-device preference, spatial ARKit fields, session-local coordinates.
- [Apple ARFrame](https://developer.apple.com/documentation/arkit/arframe): synchronized image, camera, timestamp, depth.
- [Apple sceneDepth](https://developer.apple.com/documentation/arkit/arframe/scenedepth): optional scene-depth configuration and hardware support.
- [Apple Core Haptics](https://developer.apple.com/documentation/corehaptics): engine and hardware capabilities.
