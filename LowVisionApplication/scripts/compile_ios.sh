#!/bin/bash
# Direct SDK compile/link check, useful even when Xcode's IDE plugins cannot load.
# Does not package, sign, install, or run an iOS app.
set -euo pipefail
cd "$(dirname "$0")/.."
DEVELOPER_DIR_PATH="$(xcode-select -p)"
TOOLCHAIN="$DEVELOPER_DIR_PATH/Toolchains/XcodeDefault.xctoolchain/usr/bin"
SDK="$DEVELOPER_DIR_PATH/Platforms/iPhoneOS.platform/Developer/SDKs/iPhoneOS.sdk"
OUTPUT_DIR="$(mktemp -d /tmp/blind-navigator-ios.XXXXXX)"
trap 'rm -rf "$OUTPUT_DIR"' EXIT
"$TOOLCHAIN/clang++" -std=c++20 -fobjc-arc -fmodules -fmodules-cache-path="$OUTPUT_DIR/cache" -target arm64-apple-ios17.0 -isysroot "$SDK" -c ios/BlindNavigator/Bridge/NavigatorBridge.mm -o "$OUTPUT_DIR/bridge.o"
"$TOOLCHAIN/clang++" -std=c++20 -target arm64-apple-ios17.0 -isysroot "$SDK" -c ios/BlindNavigator/Backend/NavigatorBackend.cpp -o "$OUTPUT_DIR/backend.o"
"$TOOLCHAIN/swiftc" -swift-version 5 -target arm64-apple-ios17.0 -sdk "$SDK" -module-cache-path "$OUTPUT_DIR/cache" -import-objc-header ios/BlindNavigator/Bridge/BlindNavigator-Bridging-Header.h ios/BlindNavigator/App/*.swift "$OUTPUT_DIR/bridge.o" "$OUTPUT_DIR/backend.o" -lc++ -o "$OUTPUT_DIR/BlindNavigator"
echo "Swift + Objective-C++ + C++ compiled and linked for arm64 iOS 17."
