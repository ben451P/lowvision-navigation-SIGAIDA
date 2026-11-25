#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace navigator {
// Borrowed views: valid only during Backend::process. Strides are BYTES.
struct Plane {
    const void* data = nullptr;
    std::size_t width = 0, height = 0, bytesPerRow = 0;
};
struct Frame {
    std::string sessionID;
    std::uint64_t frameID = 0;
    double timestamp = 0; // ARFrame monotonic seconds, not Unix time.
    Plane y, cbcr; // Native, unrotated 420f/420v NV12; CbCr interleaved.
    std::uint32_t pixelFormat = 0;
    Plane depth, confidence; // Optional Float32 meters / UInt8 (0,1,2).
    std::array<float, 16> cameraToWorld{}; // Column-major, meters.
    std::array<float, 9> intrinsics{}; // Column-major, native image pixels.
    bool trackingNormal = false;
};
enum class Status { unavailable, searching, found, hazard, invalidFrame };
struct Result {
    Status status = Status::unavailable;
    std::string message = "Backend not connected. Camera data reached the C++ adapter.";
    double distanceMeters = -1; // Unknown; never substitute zero.
};
class Backend {
public:
    Result process(const Frame& frame, const std::string& target);
};
}
