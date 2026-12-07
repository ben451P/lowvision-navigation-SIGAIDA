#pragma once
#include "NavigatorBackend.hpp"
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <sqlite3.h>
#include <string>
#include <vector>

namespace navigator {
// Port of the team's crop, unit-vector cosine matching and persistent item store.
class PersonalRecognition {
  public:
    PersonalRecognition(Ort::Env &env, const std::string &model, const std::string &identity,
                        const std::string &database);
    ~PersonalRecognition();
    PersonalRecognition(const PersonalRecognition &) = delete;
    std::vector<float> embed(const cv::Mat &bgr);
    cv::Mat crop(const cv::Mat &image, const cv::Rect2f &box) const;
    void enroll(const std::string &name, const std::string &category,
                const std::vector<float> &vector, bool negative = false);
    std::vector<SavedItem> items();
    void clear();
    std::string category(const std::string &name);
    bool hasEnrollment(const std::string &name);
    void requireEnrollment(const std::string &name);
    // Returns accepted cosine score, or -1. Never falls back to category matching.
    float score(const std::string &name, const std::vector<float> &vector);

  private:
    Ort::Session session{nullptr};
    sqlite3 *db = nullptr;
    std::string identity;
    size_t dimension = 0;
};
} // namespace navigator
