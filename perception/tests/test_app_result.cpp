#include "app_result.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

void expect(const navigator::Result &result, navigator::Status status, const char *text) {
    check(result.status == status, "Wrong app status");
    check(result.message.find(text) != std::string::npos, "Missing user-facing explanation");
    check(result.distanceMeters == -1, "Detection must not invent distance");
}
} // namespace

int main() {
    try {
        const Detection chair{{10, 20, 30, 40}, 0.9f, 1, {}};
        const Detection person{{1, 2, 3, 4}, 0.8f, 0, {}};
        const Detection waterBottle{{10, 20, 30, 40}, 0.9f, 15, {}};
        expect(makeAppResult({person, chair}, "chair"), navigator::Status::found,
               "detected in the current image");
        expect(makeAppResult({chair}, " \tCHAIR\r\n"), navigator::Status::found, "Chair");
        expect(makeAppResult({person}, "chair"), navigator::Status::searching, "chair");
        expect(makeAppResult({}, "chair"), navigator::Status::searching, "chair");
        expect(makeAppResult({waterBottle}, "water bottle"), navigator::Status::found,
               "Water bottle detected in the current image.");
        expect(makeAppResult({chair}, "water bottle"), navigator::Status::searching,
               "Searching for water bottle.");
        expect(makeAppResult({chair}, "toaster"), navigator::Status::unavailable, "not supported");
        expect(makeAppResult({}, " \t\n"), navigator::Status::invalidFrame, "target");
        const std::vector<std::string> legacy(yoloeClassNames().begin(), yoloeClassNames().begin() + 15);
        expect(makeAppResult({chair}, "chair", legacy), navigator::Status::found, "Chair");
        expect(makeAppResult({chair}, "water bottle", legacy), navigator::Status::unavailable, "not supported");
        expect(makeAppResult({waterBottle}, "water bottle", legacy), navigator::Status::invalidFrame, "Invalid");
        auto bad = chair;
        bad.classId = -1;
        expect(makeAppResult({bad, chair}, "chair"), navigator::Status::invalidFrame, "Invalid");
        expect(makeAppResult({bad}, "toaster"), navigator::Status::invalidFrame, "Invalid");
        bad.classId = 23;
        expect(makeAppResult({chair, bad}, "chair"), navigator::Status::invalidFrame, "Invalid");
        for (float confidence : {std::numeric_limits<float>::quiet_NaN(), -0.1f, 1.1f}) {
            bad = chair;
            bad.confidence = confidence;
            expect(makeAppResult({bad}, "chair"), navigator::Status::invalidFrame, "Invalid");
        }
        for (cv::Rect2f box : {cv::Rect2f{0, 0, 0, 10}, cv::Rect2f{-1, 0, 10, 10},
                               cv::Rect2f{0, 0, 10, std::numeric_limits<float>::infinity()}}) {
            bad = chair;
            bad.box = box;
            expect(makeAppResult({bad}, "chair"), navigator::Status::invalidFrame, "Invalid");
        }
        const auto example = makeAppResult({chair}, "chair");
        std::cout << "App result contract passed. Example: " << example.message
                  << " Distance: " << example.distanceMeters << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
