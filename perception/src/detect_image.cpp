// Purpose: run the detector on one saved image from the command line.
// Print detections and save an annotated image. Useful for repeatable debugging
// and regression checks without requiring a camera.
#include "detector.hpp"
#include "preprocess.hpp"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>

int main(int argc, char *argv[]) {
    // argv[0] is the executable; the three required arguments follow it.
    if (argc != 4) {
        std::cerr << "Usage: detect_image <model.onnx> <input-image> <output-image>\n";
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
        validateYoloeModel(session);
        auto input = preprocessRgbChw(image);
        const auto detections = detect(session, input);
        std::cout << "Detections: " << detections.size() << '\n';
        for (const auto &detection : detections)
            std::cout << "  " << yoloeClassNames()[detection.classId] << " (class "
                      << detection.classId << ") confidence " << detection.confidence << " box ["
                      << detection.box.x << ',' << detection.box.y << ',' << detection.box.width
                      << ',' << detection.box.height << "]\n";

        // imwrite saves the annotated original-size image; its directory must exist.
        drawDetections(image, detections, yoloeClassNames());
        if (!cv::imwrite(argv[3], image)) {
            std::cerr << "Could not save image: " << argv[3] << '\n';
            return 1;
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
