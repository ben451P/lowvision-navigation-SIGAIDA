# Blind Navigator — iOS team prototype

A deliberately small SwiftUI frontend for the SIGAIDA Blind Navigator project. Based on the [team document](https://docs.google.com/document/d/1x9dq6CDGa8zLRoPmHi6Z-89IfrgJ4jjhBh1WBJR0trI/edit), including the iOS responsibilities, spatial team's ARKit requirements, and on-device C++ architecture.

## Run

1. Open `ios/BlindNavigator.xcodeproj` in Xcode.
2. Select the **BlindNavigator** scheme and an iPhone simulator or physical iPhone (iOS 17+).
3. For a physical phone, choose your development team under Signing & Capabilities and use a unique bundle identifier if required. Enable Developer Mode on the phone.
4. Run. **Demo mode is on by default.** Enter an object name, tap **Start finding**, then **Next demo step** to walk through searching, left/far, ahead/near, hazard, and arrival examples.
5. For ARKit, stop the demo, disable Demo mode, and start on a supported physical iPhone. Grant camera permission. Live mode shows the camera preview, tracking, frame count, resolution, depth availability, and camera position.

Live camera data crosses a real Objective-C++ bridge into `navigator::Backend::process`. That adapter currently returns **Backend not connected**. This is an integration scaffold, not an object detector. No perception/model/navigation backend or repository was present in the supplied workspace. Demo results are scripted, do not use the camera, and never appear as live detections.

No packages, server, API key, account, network permission, or LiDAR requirement. Only devices with supported scene depth provide depth/confidence maps. Camera data is neither uploaded nor saved.

## What is implemented

- One screen: target text entry, start/stop, guidance, repeat, speech/vibration switches, session diagnostics.
- Dynamic Type, standard VoiceOver controls, spoken guidance via AVSpeechSynthesizer or VoiceOver announcements.
- Core Haptics target pulse and triple hazard pulse; spoken left/ahead/right direction. Haptics do not encode direction. Physical-device testing is still required.
- ARKit world tracking and synchronized image/pose/intrinsics/depth capture.
- Synchronous C++ adapter on a serial background queue, at most one frame in flight, at most 5 submissions/second; extra frames dropped.
- Permission, unsupported-device, tracking-loss, interruption, backgrounding, stale-output, and session-error handling. Resume requires Start and creates a new coordinate session.
- Borrowed pixel buffer locking and explicit byte strides at the C++ boundary.

## Ownership boundary

iOS supplies camera images and ARKit measurements and presents the backend's results. The bridge copies existing pose/intrinsics values; it does not apply transformations or calculate object positions. Image preprocessing, detections, depth interpretation, coordinate conversions, distance/bearing, mapping, personalization and hazard logic remain with the respective backend teams. The integration plan maps each input requested in the team document to the field we supply.

## Team handoff

- [Paste-ready iOS integration plan](docs/IOS_INTEGRATION_PLAN.md)
- [Frame contract and ownership](docs/FRAME_CONTRACT.md)
- [Validation and device checklist](docs/VALIDATION.md)
- C++ connection point: `ios/BlindNavigator/Backend/NavigatorBackend.cpp`
- Swift session owner: `ios/BlindNavigator/App/NavigatorModel.swift`

The Google Doc has not been edited. The plan is ready to paste into the iOS team's tab. This folder was empty and has no Git remote, so no branch or push was attempted.

## Checks

```bash
./scripts/check.sh         # Native C++ contract tests with ASan/UBSan + plist/project lint
./scripts/compile_ios.sh   # Compile and link all Swift/ObjC++/C++ for arm64 iOS
xcodebuild -project ios/BlindNavigator.xcodeproj -scheme BlindNavigator \
  -sdk iphoneos -configuration Debug -derivedDataPath /tmp/BlindNavigator-build \
  CODE_SIGNING_ALLOWED=NO build
```

The first two checks pass. The original Xcode plugin mismatch was resolved sufficiently for the user’s November 3 `xcodebuild -list` command to load the project successfully. A full packaged build/run still needs verification. The direct compile/link check does not replace signing, installation, simulator execution, or device testing. See the validation report.

If source files are added, run `python3 scripts/generate_project.py` to regenerate the checked-in dependency-free Xcode project. This resets project build settings, including any locally selected signing team; set that again afterward.

## Scope kept small

No personal-object enrollment, models, SQLite storage, ARWorldMap persistence, route planning, raycast distance guessing, Apple Watch app, speech recognition, cloud backend, or elaborate visual design. These are deferred to the owning teams or a later iOS milestone. The prototype is for supervised demonstrations, not independent navigation.
