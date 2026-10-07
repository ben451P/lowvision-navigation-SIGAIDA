#include "detector.hpp"
#include "preprocess.hpp"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>

int main(int argc, char *argv[]) {
    if (argc != 4) {
        std::cerr << "Usage: detect_image <model.onnx> <input-image> <output-image>\n";
        return 1;
    }
    try {
        cv::Mat image = cv::imread(argv[2], cv::IMREAD_COLOR);
        if (image.empty()) {
            std::cerr << "Could not load image: " << argv[2] << '\n';
            return 1;
        }

        Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "detect_image");
        Ort::SessionOptions options;
        const std::filesystem::path modelPath{argv[1]};
        Ort::Session session(environment, modelPath.c_str(), options);
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
            throw std::runtime_error("Expected one detector input and one output");
        auto inputInfo = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        const auto shape = inputInfo.GetShape();
        if (inputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            shape.size() != 4 || (shape[0] != 1 && shape[0] != -1) || shape[1] != 3 ||
            shape[2] <= 0 || shape[3] <= 0)
            throw std::runtime_error("Expected float32 detector input [1, 3, height, width]");

        const cv::Size inputSize(static_cast<int>(shape[3]), static_cast<int>(shape[2]));
        std::vector<float> input = preprocessRgbChw(image, inputSize);
        const auto detections = detect(session, input, inputSize, image.size());
        std::cout << "Detections: " << detections.size() << '\n';
        for (const auto &detection : detections)
            std::cout << "  class " << detection.classId << " confidence " << detection.confidence
                      << " box [" << detection.box.x << ',' << detection.box.y << ','
                      << detection.box.width << ',' << detection.box.height << "]\n";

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
