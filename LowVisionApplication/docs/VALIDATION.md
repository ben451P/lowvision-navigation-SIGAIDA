# Validation report

Checked November 2, 2026 (America/Chicago).

November 3 update: after repairing Xcode components, the user successfully ran `xcodebuild -list` and listed the target and scheme. The earlier plugin error below records the original build attempt; full packaging and runtime checks remain unverified.

## Completed checks

| Check | Result |
| --- | --- |
| `./scripts/check.sh` | Passed |
| Native C++ tests with AddressSanitizer and UndefinedBehaviorSanitizer | Passed |
| Valid padded NV12 planes with and without depth | Accepted; returns unavailable with unknown distance |
| Null image pointer, invalid chroma/depth stride, mismatched confidence dimensions, confidence without depth | Rejected |
| Non-finite timestamp/intrinsics/pose, empty session ID or target | Rejected |
| Info.plist and Xcode project syntax (`plutil`) | Passed |
| `./scripts/compile_ios.sh` | All Swift, Objective-C++, and C++ sources compiled and linked into an arm64 iOS executable against the installed iOS SDK, targeting iOS 17 |
| Full `xcodebuild` | Blocked before app compilation by installed Xcode plugin dependency mismatch |

The machine reports Xcode 27.0, build 27A266a. `xcodebuild` fails loading `IDESimulatorFoundation` because `/Library/Developer/PrivateFrameworks/DVTDownloads.framework` lacks a referenced `DownloadableAssetType.developerDocumentation` symbol. Xcode suggests `xcodebuild -runFirstLaunch`. No Xcode installation or system framework changes were made. Complete/reconcile the Xcode installation, then rerun the README build command.

Direct compile/link verifies source/API compatibility and symbol resolution. It does **not** verify Xcode packaging, signing, launching, runtime layout, camera behavior, or accessibility. Simulator access also failed in the sandbox, so no simulator or device runtime result is claimed.

## Manual demo checklist (pending)

1. Open the project and run on a simulator. Confirm demo mode is on, camera is off, and the label explicitly says results are simulated.
2. Enter “water bottle”; start and advance through all five demo steps. Confirm the messages include the entered target. Stop and confirm the next-step control disappears.
3. Enter whitespace only and start; confirm the app asks for a target instead of starting.
4. Turn speech and vibration off separately. Confirm text remains available. Check Repeat guidance with speech enabled.
5. Enable VoiceOver and largest accessibility text sizes. Navigate all controls, edit the target, start, repeat, advance, and stop. Confirm content scrolls without hiding controls.

## Physical iPhone checklist (pending)

1. Select signing team, install on an iOS 17+ iPhone with AR world tracking support, stop demo, disable Demo mode, and start.
2. Test first camera permission grant and denial separately. Denial must expose Open Settings and allow using demo mode.
3. Confirm camera preview and live frame/position diagnostics update, with “Backend not connected” rather than any detection claim.
4. Test a device with scene-depth support and one without. Both should capture; unsupported depth must display unavailable.
5. Move quickly or cover the camera. Confirm limited tracking pauses guidance. In a textured, lit scene, confirm normal tracking resumes.
6. Background the app, lock the phone, and trigger a camera interruption. Confirm capture/feedback stops and a new explicit Start is required.
7. Start/stop rapidly. Confirm no old result appears after Stop or during a newer session.
8. With demo mode on, check speech, VoiceOver announcements, the target pulse, stronger near pulse, and triple hazard pulse. Confirm physical haptic output is distinguishable. Simulator cannot validate haptics.
9. With the real backend linked, inject delayed processing (>2 seconds), backend errors, unknown distances, and hazards; confirm stale results are suppressed and hazard messages take priority.
10. Profile battery, frame cadence, inference latency, memory, and thermal behavior during a five-minute supervised capture. The five-Hz cap is a conservative prototype setting, not a measured navigation performance claim.

## Integration checks (pending other teams' modules)

- Verify YCbCr conversion including full/video range and color metadata assumptions.
- Verify model coordinate transforms on a known image, especially portrait UI versus native camera buffer orientation.
- Verify image/depth scaling and camera-to-world matrix layout against measured scene geometry.
- Verify the backend clears or partitions map state on a new session ID.
- Verify no borrowed pixel buffer pointer survives `Backend::process`.
- Verify missing depth stays unknown and stale map entries cannot generate misleading guidance.

No perception, personalization, spatial map, hazard model, or persistent storage implementation has been validated by these iOS-only checks.
