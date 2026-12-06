#!/bin/bash
# Requires scripts/prepare_ipad.py. Produces a complete unsigned device app.
set -euo pipefail
cd "$(dirname "$0")/.."
xcodebuild -project ios/BlindNavigator.xcodeproj -scheme BlindNavigator \
  -sdk iphoneos -configuration Release -derivedDataPath /tmp/SIGAIDA-ipad-build \
  CODE_SIGNING_ALLOWED=NO build
