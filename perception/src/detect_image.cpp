#include "detector.hpp"
#include "preprocess.hpp"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>

// Connects everything into a runnable program.
// The entry point of the program detect_image.exe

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
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
            throw std::runtime_error("Expected one detector input and one output");
        // Accept batch 1 (or a dynamic batch dimension, executed as 1), three channels,
        // and fixed positive height/width. Shape alone cannot verify RGB or normalization.
        auto inputInfo = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        const auto shape = inputInfo.GetShape();
        if (inputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            shape.size() != 4 || (shape[0] != 1 && shape[0] != -1) || shape[1] != 3 ||
            shape[2] <= 0 || shape[3] <= 0)
            throw std::runtime_error("Expected float32 detector input [1, 3, height, width]");

        // Tensor dimensions are H,W, while cv::Size takes W,H.
        // Keep the original image for drawing and its dimensions for coordinate reversal.
        const cv::Size inputSize(static_cast<int>(shape[3]), static_cast<int>(shape[2]));
        std::vector<float> input = preprocessRgbChw(image, inputSize);
        const auto detections = detect(session, input, inputSize, image.size());
        std::cout << "Detections: " << detections.size() << '\n';
        for (const auto &detection : detections)
            std::cout << "  class " << detection.classId << " confidence " << detection.confidence
                      << " box [" << detection.box.x << ',' << detection.box.y << ','
                      << detection.box.width << ',' << detection.box.height << "]\n";

        // No class-name list is supplied, so the saved image uses numeric class IDs.
        // imwrite saves the annotated original-size image; its directory must exist.
        drawDetections(image, detections);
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
