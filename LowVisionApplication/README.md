# Blind Navigator — on-device iPad / iPhone app

This branch runs live detection, personal recognition, hazard priority, and spatial
memory in the installed app. There is no companion URL or token.

Start with [the on-device build/install guide](docs/ON_DEVICE.md). The app supports
both iPad and iPhone on iOS/iPadOS 17+, in portrait, with optional ARKit scene depth.
The category picker reflects the bundled model's actual vocabulary.

```bash
# From the repository root, after preparing dependencies/model resources:
LowVisionApplication/scripts/check.sh
LowVisionApplication/scripts/compile_ios.sh
open LowVisionApplication/ios/BlindNavigator.xcodeproj
```

Choose a signing team and physical device in Xcode to install. Unsigned builds cannot
be installed directly on an iPad. No signing/account settings are committed.

`CompanionClient.swift` is retained for comparison but excluded from this branch's
Xcode target. The older integration documents describe the pre-port scaffold; the
current architecture, limitations, and changes by team are in `docs/ON_DEVICE.md`.
