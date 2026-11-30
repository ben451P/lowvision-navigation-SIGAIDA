// Purpose: run the detector on one saved image from the command line.
// Print detections and save an annotated image. Useful for repeatable debugging
// and regression checks without requiring a camera.
#include "app_result.hpp"
#include "detector.hpp"
#include "preprocess.hpp"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
const char *statusName(navigator::Status status) {
    switch (status) {
    case navigator::Status::unavailable:
        return "unavailable";
    case navigator::Status::searching:
        return "searching";
    case navigator::Status::found:
        return "found";
    case navigator::Status::hazard:
        return "hazard";
    case navigator::Status::invalidFrame:
        return "invalidFrame";
    }
    throw std::logic_error("Unknown app result status");
}
} // namespace

int main(int argc, char *argv[]) {
    // Three required arguments plus an optional target class, quoted if it contains spaces.
    if (argc != 4 && argc != 5) {
        std::cerr << "Usage: detect_image <model.onnx> <input-image> <output-image> [target]\n";
        return 1;
    }
    // Report library and validation failures as a nonzero exit status for shell callers.
    try {
        cv::Mat image = cv::imread(argv[2], cv::IMREAD_COLOR);
        if (image.empty()) {
            std::cerr << "Could not load image: " << argv[2] << '\n';
            return 1;
        }

        // The environment must remain alive while the session is in use.
        // filesystem::path supplies the platform-native model path to ONNX Runtime.
        Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "detect_image");
        Ort::SessionOptions options;
        const std::filesystem::path modelPath{argv[1]};
        Ort::Session session(environment, modelPath.c_str(), options);
        const auto classes = validateYoloeModel(session);
        auto input = preprocessRgbChw(image);
        const auto detections = detect(session, input);
        std::cout << "Detections: " << detections.size() << '\n';
        for (const auto &detection : detections)
            std::cout << "  " << classes[detection.classId] << " (class "
                      << detection.classId << ") confidence " << detection.confidence << " box ["
                      << detection.box.x << ',' << detection.box.y << ',' << detection.box.width
                      << ',' << detection.box.height << "]\n";

        // imwrite saves the annotated original-size image; its directory must exist.
        drawDetections(image, detections, classes);
        if (!cv::imwrite(argv[3], image)) {
            std::cerr << "Could not save image: " << argv[3] << '\n';
            return 1;
        }
        if (argc == 5) {
            const auto result = makeAppResult(detections, argv[4], classes);
            std::cout << "App result:\n"
                      << "  status: " << statusName(result.status) << '\n'
                      << "  message: " << result.message << '\n'
                      << "  distanceMeters: " << result.distanceMeters << '\n';
        }
    } catch (const Ort::Exception &error) {
        std::cerr << "ONNX Runtime error: " << error.what() << '\n';
        return 1;
    } catch (const cv::Exception &error) {
        std::cerr << "OpenCV error: " << error.what() << '\n';
        return 1;
    } catch (const std::exception &error) {
        std::cerr << "Detection error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
