# SIGAIDA Blind Navigator — standalone iPad branch

`codex/ipad-on-device` moves the live pipeline into the native Swift/C++ app:

```text
ARKit camera / optional depth
  → Core Image upright pixels
  → team C++ preprocessing + YOLOE ONNX detection (including masks)
  → MobileCLIP2 ONNX personal recognition + local SQLite enrollment
  → C++ hazard rules + team C++ spatial projection / session memory
  → Swift speech, haptics and guidance
```

No Mac companion, pairing token, Python runtime, model download, or network connection
is used by the installed app. Build-time model export and native library setup happen
on the Mac. The current bundled detector is the validated **15-class** export; the UI
lists its actual classes. Personal recognition works within those detected categories.

Open `LowVisionApplication/ios/BlindNavigator.xcodeproj`, select **BlindNavigator**,
choose your connected iPad and signing team, and run. The prepared models and libraries
are available locally but Git-ignored. A fresh checkout needs the setup commands in
[the on-device guide](LowVisionApplication/docs/ON_DEVICE.md).

The app defaults to live on-device mode. **Test real model on sample photo** runs both
bundled neural models without camera access or enrollment changes. **Demo mode** remains
an explicitly scripted alternative. Hold the device upright in portrait orientation.
Depth is optional: without reliable measurements the app reports distance unavailable.

See [team-by-team changes, validation, and installation](LowVisionApplication/docs/ON_DEVICE.md).
Physical iPad camera alignment, sustained performance and feedback still need device
validation. This is a supervised research prototype, not a validated navigation aid.

The original Python and desktop team modules remain intact. The prior Mac-assisted
workflow is preserved in [the companion demo guide](integration/COMPANION_DEMO.md);
use the original `codex/demo-integration` frontend for its pairing UI.
