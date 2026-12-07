#include "NavigatorBackend.hpp"
#include "MobilePipeline.hpp"
#include "PersonalRecognition.hpp"
#include "detector.hpp"
#include <cmath>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace navigator {
struct Backend::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "sigaida-ipad"};
    Ort::Session detector{nullptr};
    std::vector<std::string> labels;
    std::unique_ptr<PersonalRecognition> personal;
    MobilePipeline pipeline;
    Impl(const std::string &model, const std::string &encoder, const std::string &identity,
         const std::string &database, const std::string &schema)
        : pipeline(schema, database == ":memory:" ? ":memory:" : database + ".spatial") {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(2);
        detector = Ort::Session(env, model.c_str(), options);
        labels = validateYoloeModel(detector);
        personal = std::make_unique<PersonalRecognition>(env, encoder, identity, database);
    }
    std::vector<Detection> detectImage(const cv::Mat &image) {
        auto input = preprocessRgbChw(image);
        return detect(detector, input);
    }
};
Backend::Backend() = default;
Backend::~Backend() = default;
void Backend::configure(const std::string &detector, const std::string &encoder,
                        const std::string &identity, const std::string &database,
                        const std::string &schema) {
    auto ready = std::make_unique<Impl>(detector, encoder, identity, database, schema);
    impl = std::move(ready);
}
void Backend::clearMemory(bool personalOnly) {
    if (!impl) throw std::runtime_error("Models are not ready.");
    if (personalOnly) impl->personal->clear();
    impl->pipeline.clear(personalOnly);
}
void Backend::resetMotion() { if (impl) impl->pipeline.resetMotion(); }
std::vector<std::string> Backend::classes() const {
    return impl ? impl->labels : std::vector<std::string>{};
}
std::vector<SavedItem> Backend::savedItems() const {
    return impl ? impl->personal->items() : std::vector<SavedItem>{};
}
std::vector<SavedLocation> Backend::savedLocations() const {
    return impl ? impl->pipeline.locations() : std::vector<SavedLocation>{};
}
Result Backend::sample(const std::string &path) {
    if (!impl)
        return {};
    auto image = cv::imread(path);
    if (image.empty())
        throw std::runtime_error("Bundled sample photo is missing.");
    auto objects = impl->detectImage(image);
    // Exercise both bundled neural models without changing enrollment data.
    impl->personal->embed(image);
    for (const auto &d : objects)
        if (impl->labels.at(d.classId) == "person")
            return {
                Status::found,
                "Sample photo: person detected; distance unavailable. Personal encoder verified."};
    return {Status::searching, "Sample photo: no person detected."};
}
Result Backend::process(const Frame &f, const std::string &target, const std::string &personal,
                        int enrollment) {
    // An empty target is valid: it requests a scene description instead of a search.
    if (f.sessionID.empty() || !std::isfinite(f.timestamp) || !f.y.data ||
        !f.cbcr.data || !f.y.width || !f.y.height || f.y.width > 8192 || f.y.height > 8192 ||
        f.y.bytesPerRow < f.y.width || f.cbcr.bytesPerRow < f.cbcr.width * 2 ||
        f.cbcr.width * 2 != f.y.width || f.cbcr.height * 2 != f.y.height ||
        (f.depth.data &&
         (f.depth.width == 0 || f.depth.height == 0 || f.depth.width > 8192 ||
          f.depth.height > 8192 || f.depth.bytesPerRow < f.depth.width * sizeof(float))) ||
        (f.confidence.data && (!f.depth.data || f.confidence.width != f.depth.width ||
                               f.confidence.height != f.depth.height ||
                               f.confidence.bytesPerRow < f.confidence.width))) {
        return {Status::invalidFrame, "Invalid camera frame; no guidance available."};
    }
    for (float value : f.cameraToWorld)
        if (!std::isfinite(value))
            return {Status::invalidFrame, "Invalid camera pose."};
    for (float value : f.intrinsics)
        if (!std::isfinite(value))
            return {Status::invalidFrame, "Invalid camera intrinsics."};
    if (!impl)
        return {};
    if (!f.trackingNormal && !f.allowImageOnly)
        return {Status::unavailable, "Tracking unavailable. Guidance paused."};
    if (f.intrinsics[0] <= 0 || f.intrinsics[4] <= 0 || !f.bgra.data ||
        f.bgra.width != f.y.height || f.bgra.height != f.y.width ||
        f.bgra.bytesPerRow < f.bgra.width * 4)
        return {Status::invalidFrame, "Invalid upright image or camera calibration."};
    cv::Mat bgra(int(f.bgra.height), int(f.bgra.width), CV_8UC4, const_cast<void *>(f.bgra.data),
                 f.bgra.bytesPerRow),
        image;
    cv::cvtColor(bgra, image, cv::COLOR_BGRA2BGR);
    auto detections = impl->detectImage(image);
    std::vector<Observation> objects;
    for (const auto &d : detections)
        objects.push_back({impl->labels.at(d.classId), d.confidence, d.box.x, d.box.y,
                           std::min(double(image.cols), double(d.box.x + d.box.width)),
                           std::min(double(image.rows), double(d.box.y + d.box.height))});
    std::string category = canonical(target);
    int selected = -2;
    if (!personal.empty()) {
        if (!enrollment) {
            if (!impl->personal->hasEnrollment(personal))
                return {Status::readyToEnroll, "Ready to enroll " + personal +
                    ". Show one " + category + " and tap Save enrollment view."};
            category = impl->personal->category(personal);
            impl->personal->requireEnrollment(personal);
        }
        std::vector<int> indices;
        std::vector<cv::Mat> crops;
        for (size_t i = 0; i < detections.size(); ++i)
            if (canonical(objects[i].category) == category) {
                auto crop = impl->personal->crop(image, detections[i].box);
                if (!crop.empty()) {
                    indices.push_back(int(i));
                    crops.push_back(crop);
                }
            }
        if (enrollment) {
            if (crops.size() != 1)
                return {Status::enrollmentPending, crops.empty()
                    ? "Waiting to detect one " + category + ". Hold the object clearly in view."
                    : "More than one " + category + " is visible. Keep only your item in view."};
            impl->personal->enroll(personal, category, impl->personal->embed(crops[0]),
                                   enrollment == 2);
            return {Status::enrolled, enrollment == 2 ? "Saved a lookalike for " + personal + "."
                                                       : "Saved a view of " + personal +
                                                             ". Capture 3–5 different views."};
        }
        selected = -1;
        float best = -1;
        for (size_t i = 0; i < crops.size(); ++i) {
            auto score = impl->personal->score(personal, impl->personal->embed(crops[i]));
            if (score > best) {
                best = score;
                selected = indices[i];
            }
        }
    } else if (enrollment)
        return {Status::unavailable, "Enter a personal item name first."};
    return impl->pipeline.process(f, objects, impl->labels, category, selected, personal);
}
} // namespace navigator
