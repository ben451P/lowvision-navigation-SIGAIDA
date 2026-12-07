#pragma once
#include "NavigatorBackend.hpp"
#include <vector>

namespace navigator {
struct Observation {
    std::string category;
    double confidence;
    // Upright portrait image pixels, before conversion back to the AR camera.
    double x1, y1, x2, y2;
};
// Portable port of integration/pipeline.py and hazard/hazard_filter.py.
// One serial worker owns this object and the spatial database; sessionID identifies an aligned room coordinate space.
class MobilePipeline {
  public:
    explicit MobilePipeline(const std::string &schema, const std::string &path = ":memory:");
    std::vector<SavedLocation> locations() const;
    ~MobilePipeline();
    void clear(bool personalOnly);
    void resetMotion() { havePosition = false; }
    MobilePipeline(const MobilePipeline &) = delete;
    MobilePipeline &operator=(const MobilePipeline &) = delete;
    Result process(const Frame &frame, const std::vector<Observation> &objects,
                   const std::vector<std::string> &classes, const std::string &target,
                   int selected = -2, const std::string &personal = "");

  private:
    Result processImpl(const Frame &, const std::vector<Observation> &,
                       const std::vector<std::string> &, const std::string &, int, const std::string &);
    void rememberSceneObject(const Frame &, const std::string &category, double confidence,
                             const double *point);
    void *store = nullptr;
    std::string session;
    bool persistent = false;
    double lastStamp = -1;
    std::array<double, 3> previousPosition{};
    bool havePosition = false;
};
std::string canonical(std::string value);
} // namespace navigator
