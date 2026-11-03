#include "NavigatorBackend.hpp"
#include <cmath>

namespace navigator {
Result Backend::process(const Frame& f, const std::string& target) {
    if (f.sessionID.empty() || target.empty() || !std::isfinite(f.timestamp) ||
        !f.y.data || !f.cbcr.data || !f.y.width || !f.y.height ||
        f.y.bytesPerRow < f.y.width || f.cbcr.bytesPerRow < f.cbcr.width * 2 ||
        f.cbcr.width * 2 != f.y.width || f.cbcr.height * 2 != f.y.height ||
        (f.depth.data && (f.depth.width == 0 || f.depth.height == 0 ||
                         f.depth.bytesPerRow < f.depth.width * sizeof(float))) ||
        (f.confidence.data && (!f.depth.data || f.confidence.width != f.depth.width ||
          f.confidence.height != f.depth.height || f.confidence.bytesPerRow < f.confidence.width))) {
        return {Status::invalidFrame, "Invalid camera frame; no guidance available."};
    }
    for (float value : f.cameraToWorld)
        if (!std::isfinite(value)) return {Status::invalidFrame, "Invalid camera pose."};
    for (float value : f.intrinsics)
        if (!std::isfinite(value)) return {Status::invalidFrame, "Invalid camera intrinsics."};
    // Integration seam: invoke the team's perception -> localization -> hazard pipeline here.
    // Do not retain borrowed pointers. No detection or distance is fabricated in live mode.
    return {};
}
}
