#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
cmake -S perception -B perception/build -DCMAKE_BUILD_TYPE=Debug -DSIGAIDA_TEST_MOBILE=ON
cmake --build perception/build -j 4
ctest --test-dir perception/build --output-on-failure
plutil -lint LowVisionApplication/ios/BlindNavigator/Info.plist LowVisionApplication/ios/BlindNavigator.xcodeproj/project.pbxproj

FEEDBACK_CHECK_DIR="$(mktemp -d /tmp/sigaida-feedback-check.XXXXXX)"
trap 'rm -rf "$FEEDBACK_CHECK_DIR"' EXIT
xcrun swiftc -module-cache-path "$FEEDBACK_CHECK_DIR/cache" \
  LowVisionApplication/ios/BlindNavigator/App/Feedback.swift \
  LowVisionApplication/ios/BlindNavigator/App/Narration.swift \
  LowVisionApplication/ios/BlindNavigator/App/ObjectNames.swift \
  LowVisionApplication/tests/feedback_policy_tests.swift -o "$FEEDBACK_CHECK_DIR/feedback-tests"
"$FEEDBACK_CHECK_DIR/feedback-tests"
xcrun swiftc -module-cache-path "$FEEDBACK_CHECK_DIR/cache" \
  LowVisionApplication/ios/BlindNavigator/App/NavigationMemory.swift \
  LowVisionApplication/tests/navigation_memory_tests.swift -o "$FEEDBACK_CHECK_DIR/navigation-tests"
"$FEEDBACK_CHECK_DIR/navigation-tests"
xcrun swiftc -module-cache-path "$FEEDBACK_CHECK_DIR/cache" \
  LowVisionApplication/ios/BlindNavigator/App/ObjectNames.swift \
  LowVisionApplication/tests/object_names_tests.swift -o "$FEEDBACK_CHECK_DIR/object-name-tests"
"$FEEDBACK_CHECK_DIR/object-name-tests"
