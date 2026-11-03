#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
CHECK_DIR="$(mktemp -d /tmp/blind-navigator-check.XXXXXX)"
trap 'rm -rf "$CHECK_DIR"' EXIT
xcrun clang++ -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined tests/backend_contract_tests.cpp ios/BlindNavigator/Backend/NavigatorBackend.cpp -o "$CHECK_DIR/contract-tests"
"$CHECK_DIR/contract-tests"
plutil -lint ios/BlindNavigator/Info.plist ios/BlindNavigator.xcodeproj/project.pbxproj
