#include "MobilePipeline.hpp"
#include "companion_bridge.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace navigator {
std::string canonical(std::string value) {
    auto begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos)
        return "";
    value = value.substr(begin, value.find_last_not_of(" \t\r\n") - begin + 1);
    for (char &c : value)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (value == "water bottle")
        return "bottle";
    if (value == "dining table")
        return "table";
    if (value == "sofa")
        return "couch";
    return value;
}
namespace {
void checked(int result) {
    if (result < 0)
        throw std::runtime_error(spatial_error());
}
std::string decimal(double x, int digits) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(digits) << x;
    return out.str();
}
// Reverse the clockwise rotation of native camera pixels. Use actual depth strides.
double depthAt(const Frame &f, const Observation &box) {
    if (!f.depth.data || !f.confidence.data)
        return -1;
    const double u = (box.y1 + box.y2) / 2;
    const double v = f.y.height - (box.x1 + box.x2) / 2;
    const int cx = std::clamp(int(u * f.depth.width / f.y.width), 0, int(f.depth.width) - 1);
    const int cy = std::clamp(int(v * f.depth.height / f.y.height), 0, int(f.depth.height) - 1);
    std::vector<float> values;
    for (int y = std::max(0, cy - 1); y <= std::min(int(f.depth.height) - 1, cy + 1); ++y) {
        const auto *depths =
            static_cast<const std::uint8_t *>(f.depth.data) + y * f.depth.bytesPerRow;
        const auto *confidence =
            static_cast<const std::uint8_t *>(f.confidence.data) + y * f.confidence.bytesPerRow;
        for (int x = std::max(0, cx - 1); x <= std::min(int(f.depth.width) - 1, cx + 1); ++x) {
            float z;
            std::memcpy(&z, depths + x * sizeof(float), sizeof(float));
            if (confidence[x] == 2 && std::isfinite(z) && z >= .1f && z <= 10.f)
                values.push_back(z);
        }
    }
    if (values.size() < 3)
        return -1;
    std::sort(values.begin(), values.end());
    return (values[(values.size() - 1) / 2] + values[values.size() / 2]) / 2.;
}
std::string direction(const Observation &d, double width, bool hazard = false) {
    double cx = (d.x1 + d.x2) / 2;
    return cx < width / 3 ? "left" : cx > 2 * width / 3 ? "right" : hazard ? "center" : "ahead";
}
} // namespace
MobilePipeline::MobilePipeline(const std::string &text, const std::string &path)
    : persistent(path != ":memory:") {
    store = spatial_open(path.c_str(), text.c_str());
    if (!store)
        throw std::runtime_error(spatial_error());
}
std::vector<SavedLocation> MobilePipeline::locations() const {
    std::vector<SavedLocation> out;
    for (const auto &p : spatial_locations(store))
        if (!p.personal.empty())
            out.push_back({p.room, p.identity, p.category, p.personal, p.x, p.y, p.z, p.seen});
    return out;
}
void MobilePipeline::clear(bool personalOnly) {
    checked(spatial_clear(store, personalOnly));
    resetMotion();
}
MobilePipeline::~MobilePipeline() { spatial_close(store); }
Result MobilePipeline::processImpl(const Frame &f, const std::vector<Observation> &objects,
                               const std::vector<std::string> &classes, const std::string &query,
                               int selected, const std::string &personal) {
    if (!f.trackingNormal) {
        havePosition = false;
        if (!f.allowImageOnly)
            return {Status::unavailable, "Tracking unavailable. Guidance paused."};
        // Camera-space recognition remains useful while world coordinates are untrusted.
        const std::string target = canonical(query), label = personal.empty() ? target : personal;
        const double width = f.y.height, height = f.y.width;
        int best = -1;
        for (size_t i = 0; i < objects.size(); ++i) {
            const auto &d = objects[i];
            if (!std::isfinite(d.confidence) || d.confidence < 0 || d.confidence > 1 ||
                !std::isfinite(d.x1 + d.y1 + d.x2 + d.y2) || d.x1 < 0 || d.y1 < 0 ||
                d.x2 > width || d.y2 > height || d.x2 <= d.x1 || d.y2 <= d.y1)
                throw std::invalid_argument("Invalid on-device detection");
            if (d.confidence >= .25 && canonical(d.category) == target &&
                (selected == -2 || selected == int(i)) &&
                (best < 0 || d.confidence > objects[best].confidence)) best = int(i);
        }
        if (best < 0) return {Status::searching, "Searching for " + label +
            " with the camera while spatial tracking recovers."};
        const double center = (objects[best].x1 + objects[best].x2) / (2 * width);
        const std::string bearing = center < .35 ? "on the left" : center > .65 ? "on the right" : "in the center";
        return {Status::found, label + " detected " + bearing +
            " of the camera view. Distance unavailable while tracking recovers."};
    }
    if (f.sessionID != session) {
        session = f.sessionID;
        lastStamp = -1;
        havePosition = false;
    }
    if (!std::isfinite(f.timestamp) || f.timestamp <= lastStamp)
        return {Status::unavailable, "Out-of-order frame. Guidance paused."};
    const double dt = f.timestamp - lastStamp;
    std::array<double, 3> velocity{};
    if (havePosition && dt >= .1 && dt <= 1.5) {
        for (int i = 0; i < 3; ++i)
            velocity[i] = (f.cameraToWorld[12 + i] - previousPosition[i]) / dt;
        // Reject pose jumps rather than interpreting relocalization as walking.
        if (std::hypot(velocity[0], velocity[2]) > 2.5)
            velocity = {};
    }
    for (int i = 0; i < 3; ++i)
        previousPosition[i] = f.cameraToWorld[12 + i];
    havePosition = true;
    lastStamp = f.timestamp;
    if (persistent && (!std::isfinite(f.wallTime) || f.wallTime <= 0))
        throw std::invalid_argument("Missing wall-clock timestamp for persistent memory");
    const std::string target = canonical(query), label = personal.empty() ? target : personal;
    const std::string key = personal.empty() ? "category:" + target : "personal:" + personal;
    const double width = f.y.height, height = f.y.width;
    int best = -1, hazard = -1;
    double hazardDepth = -1;
    for (size_t i = 0; i < objects.size(); ++i) {
        const auto &d = objects[i];
        if (!std::isfinite(d.confidence) || d.confidence < 0 || d.confidence > 1 ||
            !std::isfinite(d.x1 + d.y1 + d.x2 + d.y2) || d.x1 < 0 || d.y1 < 0 || d.x2 > width ||
            d.y2 > height || d.x2 <= d.x1 || d.y2 <= d.y1)
            throw std::invalid_argument("Invalid on-device detection");
        if (d.confidence < .25)
            continue;
        const auto name = canonical(d.category);
        if (name == target && (selected == -2 || selected == int(i)) &&
            (best < 0 || d.confidence > objects[best].confidence))
            best = int(i);
        const bool hazardClass = name == "chair" || name == "couch" || name == "table" ||
                                 name == "backpack" || name == "suitcase";
        const double z = depthAt(f, d);
        const bool near = z >= 0 ? z < 1 : d.y2 / height > .85 || (d.y2 - d.y1) / height > .6;
        double closingSpeed = 0;
        if (hazardClass && z > 0) {
            double k[9], m[16], point[3];
            std::copy(f.intrinsics.begin(), f.intrinsics.end(), k);
            std::copy(f.cameraToWorld.begin(), f.cameraToWorld.end(), m);
            checked(spatial_project((d.y1 + d.y2) / 2, f.y.height - (d.x1 + d.x2) / 2,
                                    z, k, m, point));
            const double dx = point[0] - m[12], dz = point[2] - m[14];
            const double range = std::hypot(dx, dz);
            if (range > .05)
                closingSpeed = (velocity[0] * dx + velocity[2] * dz) / range;
        }
        // Camera rotation, standing still and retreating do not trigger warnings.
        // Without depth we cannot establish movement toward this particular obstacle.
        if (hazardClass && near && closingSpeed > .15 && d.x2 > .30 * width && d.x1 < .70 * width &&
            (hazard < 0 || std::nearbyint(d.confidence * 1000) >
                               std::nearbyint(objects[hazard].confidence * 1000))) {
            hazard = int(i);
            hazardDepth = z;
        }
    }
    double distance = -1;
    if (best >= 0) {
        const auto &d = objects[best];
        double z = depthAt(f, d);
        if (z >= 0) {
            double k[9], m[16], point[3];
            std::copy(f.intrinsics.begin(), f.intrinsics.end(), k);
            std::copy(f.cameraToWorld.begin(), f.cameraToWorld.end(), m);
            checked(
                spatial_project((d.y1 + d.y2) / 2, f.y.height - (d.x1 + d.x2) / 2, z, k, m, point));
            distance = std::hypot(std::hypot(point[0] - m[12], point[1] - m[13]), point[2] - m[14]);
            if (!personal.empty()) {
                double previous = 0;
                const int exists = spatial_seen(store, session.c_str(), key.c_str(), &previous);
                checked(exists);
                if (!persistent || !exists || f.wallTime - previous >= 1 || f.wallTime < previous)
                    checked(spatial_remember(store, session.c_str(), key.c_str(), target.c_str(),
                                             personal.c_str(), point, d.confidence,
                                             persistent ? f.wallTime : f.timestamp));
            }
        }
    }
    if (hazard >= 0) {
        const auto &d = objects[hazard];
        auto name = canonical(d.category) == "table" ? "dining table" : d.category;
        return {Status::hazard, "Caution: " + name + " " + direction(d, width, true) + ", " +
                                    (hazardDepth < 0 ? "estimated nearby" : "nearby") +
                                    ". Pause and check your surroundings."};
    }
    // No target: describe the scene. process() attaches every recognized object.
    if (target.empty() && personal.empty())
        return {Status::searching, "Describing what is in view."};
    if (std::none_of(classes.begin(), classes.end(),
                     [&](const auto &c) { return canonical(c) == target; }))
        return {Status::unavailable,
                "Target " + target + " is not in the loaded detector vocabulary."};
    if (best >= 0)
        return {Status::found,
                label + " detected " + direction(objects[best], width) + ", " +
                    (distance < 0 ? "distance unavailable"
                                  : "about " + decimal(distance, 1) + " meters away") +
                    ".",
                distance};
    // Categories do not identify individual objects. Never read a category location.
    if (personal.empty())
        return {Status::searching, "Searching the current room for " + label + "."};
    if (persistent) {
        const auto saved = locations();
        // Prefer a usable location in the aligned coordinate space. A newer unaligned
        // map must not suppress recall in the active map.
        for (const auto &p : saved) {
            if (p.identity != key)
                continue;
            if (p.room != session)
                continue;
            const double age = f.wallTime - p.seen;
            if (age < 0)
                break; // Clock moved backwards; do not claim freshness.
            const double dx = p.x - f.cameraToWorld[12], dy = p.y - f.cameraToWorld[13],
                         dz = p.z - f.cameraToWorld[14];
            // Portrait screen-right is native camera +Y after clockwise image rotation.
            const double right = dx * f.cameraToWorld[4] + dy * f.cameraToWorld[5] +
                                 dz * f.cameraToWorld[6];
            const double forward = -(dx * f.cameraToWorld[8] + dy * f.cameraToWorld[9] +
                                     dz * f.cameraToWorld[10]);
            const double meters = std::hypot(std::hypot(dx, dy), dz);
            const std::string bearing =
                forward < 0 ? "behind you"
                : std::abs(right) < .3 * std::max(forward, .1) ? "ahead"
                : right < 0 ? "to your left" : "to your right";
            Result recall{Status::searching, "Last known location of " + label + " is " + bearing +
                ", about " + decimal(meters, 1) + " meters away. Seen " + decimal(age / 60, 0) +
                " minutes ago; it may have moved. Scan to confirm."};
            // Supply aligned coordinates immediately; UI list refresh is not navigation state.
            recall.targetWorld = {p.x, p.y, p.z};
            return recall;
        }
        if (std::any_of(saved.begin(), saved.end(), [&](const auto &p) { return p.identity == key; }))
            return {Status::searching, "Restore the saved environment for " + label +
                " to align its coordinates before navigating."};
        return {Status::searching, "Searching for " + label + "."};
    }
    double seen = 0;
    int found = spatial_seen(store, session.c_str(), key.c_str(), &seen);
    checked(found);
    if (found && f.timestamp - seen >= 0 && f.timestamp - seen <= 30)
        return {Status::searching, label + " was seen " + decimal(f.timestamp - seen, 0) +
                                       " seconds ago in this session; scan again to confirm."};
    return {Status::searching, "Searching for " + label + "."};
}
} // namespace navigator

namespace navigator {
Result MobilePipeline::process(const Frame &f, const std::vector<Observation> &objects,
                               const std::vector<std::string> &classes, const std::string &query,
                               int selected, const std::string &personal) {
    auto result = processImpl(f, objects, classes, query, selected, personal);
    if (result.status == Status::unavailable || result.status == Status::invalidFrame)
        return result;
    if (!f.trackingNormal) {
        // Describe and Find remain live during map alignment, without any world-space output.
        if (query.empty() && personal.empty()) result.message = "Describing what is in view.";
        for (const auto &d : objects)
            if (d.confidence >= .25)
                result.scene.push_back({d.category, d.confidence, direction(d, f.y.height)});
        std::stable_sort(result.scene.begin(), result.scene.end(), [](const auto &a, const auto &b) {
            return a.confidence > b.confidence;
        });
        return result;
    }
    if (result.status == Status::found && !personal.empty()) {
        int best = -1;
        for (size_t i = 0; i < objects.size(); ++i)
            if (canonical(objects[i].category) == canonical(query) && objects[i].confidence >= .25 &&
                (selected == -2 || selected == int(i)) &&
                (best < 0 || objects[i].confidence > objects[best].confidence)) best = int(i);
        if (best >= 0) {
            const auto &d = objects[best];
            double z = depthAt(f, d);
            if (z > 0) {
                double k[9], m[16], point[3];
                std::copy(f.intrinsics.begin(), f.intrinsics.end(), k);
                std::copy(f.cameraToWorld.begin(), f.cameraToWorld.end(), m);
                checked(spatial_project((d.y1 + d.y2) / 2, f.y.height - (d.x1 + d.x2) / 2,
                                        z, k, m, point));
                result.targetWorld.assign(point, point + 3);
            }
        }
    }
    double nearest = 10;
    for (const auto &d : objects) {
        if (canonical(d.category) != "door" || d.confidence < .5) continue;
        // Sample near both jambs. Center depth can see the far room through an open door.
        auto left = d, right = d;
        const double inset = (d.x2 - d.x1) * .08;
        left.x1 = left.x2 = d.x1 + inset;
        right.x1 = right.x2 = d.x2 - inset;
        const double lz = depthAt(f, left), rz = depthAt(f, right);
        if (lz <= 0 || rz <= 0 || std::abs(lz - rz) > .5) continue;
        const double z = (lz + rz) / 2;
        if (z >= nearest) continue;
        double k[9], m[16], point[3], edgeA[3], edgeB[3];
        std::copy(f.intrinsics.begin(), f.intrinsics.end(), k);
        std::copy(f.cameraToWorld.begin(), f.cameraToWorld.end(), m);
        checked(spatial_project((d.y1 + d.y2) / 2, f.y.height - (d.x1 + d.x2) / 2,
                                z, k, m, point));
        checked(spatial_project((d.y1 + d.y2) / 2, f.y.height - d.x1, z, k, m, edgeA));
        checked(spatial_project((d.y1 + d.y2) / 2, f.y.height - d.x2, z, k, m, edgeB));
        const double width = std::hypot(std::hypot(edgeA[0] - edgeB[0], edgeA[1] - edgeB[1]),
                                        edgeA[2] - edgeB[2]);
        if (width < .5 || width > 2.5) continue;
        result.doorWorld.assign(point, point + 3);
        result.doorWidth = width;
        nearest = z;
    }
    // Every recognized object, independent of the target, with the same confidence
    // threshold, direction thirds and depth sampling as target guidance.
    const double imageWidth = f.y.height;
    for (const auto &d : objects) {
        if (d.confidence < .25)
            continue;
        SceneObject seen{d.category, d.confidence, direction(d, imageWidth)};
        const double z = depthAt(f, d);
        if (z > 0) {
            double k[9], m[16], point[3];
            std::copy(f.intrinsics.begin(), f.intrinsics.end(), k);
            std::copy(f.cameraToWorld.begin(), f.cameraToWorld.end(), m);
            checked(spatial_project((d.y1 + d.y2) / 2, f.y.height - (d.x1 + d.x2) / 2,
                                    z, k, m, point));
            seen.distanceMeters =
                std::hypot(std::hypot(point[0] - m[12], point[1] - m[13]), point[2] - m[14]);
            seen.world.assign(point, point + 3);
        }
        result.scene.push_back(std::move(seen));
    }
    // Nearest measured objects first, then unmeasured ones, most confident first.
    std::stable_sort(result.scene.begin(), result.scene.end(), [](const auto &a, const auto &b) {
        const bool aMeasured = a.distanceMeters >= 0, bMeasured = b.distanceMeters >= 0;
        if (aMeasured != bMeasured)
            return aMeasured;
        if (aMeasured && a.distanceMeters != b.distanceMeters)
            return a.distanceMeters < b.distanceMeters;
        return a.confidence > b.confidence;
    });
    return result;
}

} // namespace navigator
