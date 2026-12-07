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

## Find-mode audio navigation

Find uses repeating beeps instead of automatic spoken directions. Enable Sound cues
and Proximity cues in Settings. Left is one low tone, right two mid-pitch tones,
and ahead one high tone; repeats speed up with measured proximity. Two falling
tones mean turn around, three rising tones mean near the target area, one low tone
means searching, two low tones mean blocked, and three falling tones mean tracking
is paused. The cue guide is also available in the app. Repeat still speaks the
current instruction; Describe retains spoken scene feedback.

Once measured, the selected object's position stays locked for that search even
when it leaves view. Generic objects use temporary spatial association, not unique
visual identity or persistent category memory. Personal objects retain their existing
persistent location memory. New searches and coordinate resets clear temporary locks.
Door targets use the measured doorway projection rather than depth through the opening.

Wall and object collision warnings play a rough triple buzz alongside target beeps.
Target bearing and proximity keep updating during warnings, including for personal
objects on tables. Warning text and Repeat retain priority.
Only a stable projected doorway's interior suppresses its associated wall warning;
a 15 cm jamb margin, adjacent walls, and detected object hazards remain active. A
projected doorway does not confirm that a door is open. Arrival means near the
measured target area (within about a meter), not confirmed physical contact.

Automated checks cover cue patterns, target-lock retention/reset, and doorway
warning exemptions. Audio usability and real doorway behavior require an iPad test.
