#include "../ios/BlindNavigator/Backend/NavigatorBackend.hpp"
#include <cassert>
#include <limits>
#include <iostream>

int main() {
    navigator::Backend backend;
    std::uint8_t y[32]{}, uv[16]{}, confidence[8]{};
    float depth[8]{};
    navigator::Frame f;
    f.sessionID = "test-session";
    f.timestamp = 12.5;
    // Padded row strides are intentional: width is not bytesPerRow.
    f.y = {y, 4, 4, 8};
    f.cbcr = {uv, 2, 2, 8};
    f.cameraToWorld = {1,0,0,0, 0,1,0,0, 0,0,1,0, 2,3,4,1};
    f.intrinsics = {100,0,0, 0,100,0, 2,2,1};
    auto result = backend.process(f, "bottle");
    assert(result.status == navigator::Status::unavailable);
    assert(result.distanceMeters == -1); // Never invent a measurement.
    f.depth = {depth, 2, 2, 16};
    f.confidence = {confidence, 2, 2, 4};
    assert(backend.process(f, "bottle").status == navigator::Status::unavailable);
    auto invalid = [&](navigator::Frame bad) {
        assert(backend.process(bad, "bottle").status == navigator::Status::invalidFrame);
    };
    auto bad = f; bad.y.data = nullptr; invalid(bad);
    bad = f; bad.cbcr.bytesPerRow = 1; invalid(bad);
    bad = f; bad.depth.bytesPerRow = 2; invalid(bad);
    bad = f; bad.y.width = 8194; invalid(bad);
    bad = f; bad.depth.height = 8193; invalid(bad);
    bad = f; bad.confidence.width = 3; invalid(bad);
    bad = f; bad.depth = {}; invalid(bad);
    bad = f; bad.timestamp = std::numeric_limits<double>::quiet_NaN(); invalid(bad);
    bad = f; bad.intrinsics[0] = std::numeric_limits<float>::infinity(); invalid(bad);
    bad = f; bad.cameraToWorld[0] = std::numeric_limits<float>::quiet_NaN(); invalid(bad);
    bad = f; bad.sessionID = ""; invalid(bad);
    // An empty target now requests a scene description: a valid frame, but these models are not loaded.
    assert(backend.process(f, "").status == navigator::Status::unavailable);
    std::cout << "Backend contract tests passed (valid padded NV12, optional depth, malformed inputs, no fabricated guidance).\n";
}
