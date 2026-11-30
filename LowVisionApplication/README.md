# Blind Navigator — iPhone integration frontend

Start with the [repository demo guide](../README.md). Open
`ios/BlindNavigator.xcodeproj`, select **BlindNavigator**, and run on an iPhone or
simulator. For a physical phone choose your signing team in Xcode.

Three explicit modes are available:

- **Demo mode:** original scripted, camera-free UI examples.
- **Companion replay:** synthetic detections/depth processed by the Mac's actual
  hazard/localization pipeline. This takes precedence over the local demo switch.
- **Live:** both switches off. ARKit captures images/pose/depth; `CompanionClient`
  sends these to the paired Mac. The Mac runs C++ perception, optional personal
  recognition, hazard priority and location memory; iOS presents speech/haptics.

**Test real model on sample photo** runs the installed detector on a saved image
through the companion; it works in the simulator with the camera off and explicitly
labels its output as a sample photo.

Companion URL and token are entered in the app. `127.0.0.1` is for the simulator;
use the Mac's Wi-Fi IP or `.local` hostname on a real phone. Frames leave the phone
for the Mac in live mode. Personal enrollment is available when a personal name
is set and the companion has recognition enabled.

The original Objective-C++ bridge remains a tested on-device integration seam;
it is not the live inference path in this branch. No Apple ONNX/OpenCV binaries or
model weights are bundled. Existing documents in `docs/` describe the original
scaffold; the root guide and `integration/README.md` describe this integration.

```bash
./scripts/check.sh
./scripts/compile_ios.sh
xcodebuild -project ios/BlindNavigator.xcodeproj -scheme BlindNavigator \
  -sdk iphonesimulator -configuration Debug -derivedDataPath /tmp/SIGAIDA-build \
  CODE_SIGNING_ALLOWED=NO build
```

Use `python3 scripts/generate_project.py` after adding sources. It resets generated
build settings, including any locally selected signing team.
