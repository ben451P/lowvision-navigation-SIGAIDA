#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace navigator {
// Borrowed views: valid only during Backend::process. Strides are BYTES.
struct Plane {
    const void *data = nullptr;
    std::size_t width = 0, height = 0, bytesPerRow = 0;
};
struct Frame {
    std::string sessionID;
    std::uint64_t frameID = 0;
    double timestamp = 0; // ARFrame monotonic seconds, not Unix time.
    double wallTime = 0; // Unix seconds for durable last-seen timestamps.
    Plane y, cbcr;        // Native, unrotated 420f/420v NV12; CbCr interleaved.
    std::uint32_t pixelFormat = 0;
    Plane bgra; // Upright portrait BGRA, rendered by Core Image with camera color metadata.
    Plane depth, confidence;               // Optional Float32 meters / UInt8 (0,1,2).
    std::array<float, 16> cameraToWorld{}; // Column-major, meters.
    std::array<float, 9> intrinsics{};     // Column-major, native image pixels.
    bool trackingNormal = false;
    bool allowImageOnly = false; // Live recognition during relocalization; no spatial outputs.
};
enum class Status { unavailable, searching, found, hazard, invalidFrame, readyToEnroll, enrollmentPending, enrolled };
// One recognized object in the current frame, whatever the selected target.
struct SceneObject {
    std::string category; // Detector label.
    double confidence = 0;
    std::string direction;      // "left", "ahead" or "right": thirds of the upright image.
    double distanceMeters = -1; // Trustworthy depth only; unknown is -1, never zero.
    std::vector<double> world;  // Aligned world position when depth is trustworthy.
};
struct Result {
    Status status = Status::unavailable;
    std::string message = "On-device models are not loaded.";
    double distanceMeters = -1; // Unknown; never substitute zero.
    std::vector<double> targetWorld;
    double doorWidth = 0;
    std::vector<double> doorWorld; // Closest measured door candidate, not proof of an opening.
    // Everything at or above the guidance confidence threshold, nearest measured first.
    std::vector<SceneObject> scene;
};
struct SavedItem { std::string name, category; int views, negatives; };
struct SavedLocation { std::string room, identity, category, personal; double x, y, z, seen; };
class Backend {
  public:
    Backend();
    ~Backend();
    Backend(const Backend &) = delete;
    Backend &operator=(const Backend &) = delete;
    void configure(const std::string &detector, const std::string &encoder,
                   const std::string &encoderIdentity, const std::string &database,
                   const std::string &spatialSchema);
    std::vector<std::string> classes() const;
    void resetMotion();
    void clearMemory(bool personalOnly);
    std::vector<SavedItem> savedItems() const;
    std::vector<SavedLocation> savedLocations() const;
    Result sample(const std::string &imagePath);
    // An empty target with no personal item describes the scene: hazards, every recognized
    // object without saving category locations, with no target-specific guidance.
    Result process(const Frame &frame, const std::string &target, const std::string &personal = "",
                   int enrollment = 0);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace navigator
