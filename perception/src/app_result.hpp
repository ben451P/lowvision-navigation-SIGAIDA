#pragma once

#include "../integration/frontend/NavigatorBackend.hpp"
#include "detector.hpp"

// Consumes already-filtered detections from detect/decodeYoloeDetections.
// Matching is case-insensitive for ASCII class names, ignoring surrounding whitespace.
// Found means visual detection only. No distance, direction, or hazard is inferred.
navigator::Result makeAppResult(const std::vector<Detection> &detections,
                                const std::string &target,
                                const std::vector<std::string> &classes = yoloeClassNames());
