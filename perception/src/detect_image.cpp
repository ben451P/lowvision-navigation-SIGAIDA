#include "detector.hpp"
#include "preprocess.hpp"
#include "yoloe_detector.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace {
float parseThreshold(const std::string &text) {
    size_t consumed = 0;
    const float value = std::stof(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value) || value <= 0 || value > 1)
        throw std::invalid_argument("Thresholds must be greater than 0 and at most 1");
    return value;
}

void makeParent(const std::filesystem::path &path) {
    if (!path.parent_path().empty())
        std::filesystem::create_directories(path.parent_path());
}

bool sameFile(const std::filesystem::path &a, const std::filesystem::path &b) {
    if (std::filesystem::absolute(a).lexically_normal() ==
        std::filesystem::absolute(b).lexically_normal())
        return true;
    return std::filesystem::exists(a) && std::filesystem::exists(b) &&
           std::filesystem::equivalent(a, b);
}
} // namespace

int main(int argc, char *argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: detect_image <model.onnx> <input-image> <output-image> "
                     "[--confidence 0.25] [--iou 0.7] [--json results.json]\n";
        return 1;
    }
    try {
        std::optional<float> requestedConfidence, requestedIou;
        std::filesystem::path jsonPath;
        for (int i = 4; i < argc; i += 2) {
            if (i + 1 == argc)
                throw std::invalid_argument("Missing option value");
            const std::string option = argv[i];
            if (option == "--confidence")
                requestedConfidence = parseThreshold(argv[i + 1]);
            else if (option == "--iou")
                requestedIou = parseThreshold(argv[i + 1]);
            else if (option == "--json")
                jsonPath = argv[i + 1];
            else
                throw std::invalid_argument("Unknown option: " + option);
        }
        const std::filesystem::path modelPath{argv[1]}, inputPath{argv[2]}, outputPath{argv[3]};
        if (sameFile(outputPath, inputPath) || sameFile(outputPath, modelPath) ||
            (!jsonPath.empty() && (sameFile(jsonPath, inputPath) || sameFile(jsonPath, modelPath) ||
                                   sameFile(jsonPath, outputPath))))
            throw std::invalid_argument("Output files must differ from the photo and model inputs");
        cv::Mat image = cv::imread(inputPath.string(), cv::IMREAD_COLOR);
        if (image.empty())
            throw std::runtime_error("Could not load photo: " + inputPath.string());
        Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "detect_image");
        Ort::SessionOptions options;
        Ort::Session session(environment, modelPath.c_str(), options);
        const auto contract = readYoloeContract(session);
        if (contract && contract->endToEnd && requestedIou)
            throw std::invalid_argument("This export is NMS-free; --iou does not apply");
        const float confidence = requestedConfidence.value_or(contract ? 0.25f : 0.4f);
        const float iou = requestedIou.value_or(contract ? 0.7f : 0.45f);
        std::vector<Detection> detections;
        std::vector<std::string> labels;
        const auto start = std::chrono::steady_clock::now();
        if (contract) {
            labels = contract->labels;
            detections = detectYoloe(session, image, *contract, confidence, iou);
        } else {
            if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
                throw std::runtime_error("Unrecognized model. For YOLOE use tools/export_yoloe.py");
            auto inputType = session.GetInputTypeInfo(0);
            auto inputInfo = inputType.GetTensorTypeAndShapeInfo();
            const auto shape = inputInfo.GetShape();
            if (inputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                shape.size() != 4 || (shape[0] != 1 && shape[0] != -1) || shape[1] != 3 ||
                shape[2] <= 0 || shape[3] <= 0 || shape[2] > 8192 || shape[3] > 8192)
                throw std::runtime_error("Expected float32 detector input [1, 3, height, width]");
            const cv::Size inputSize(static_cast<int>(shape[3]), static_cast<int>(shape[2]));
            auto input = preprocessRgbChw(image, inputSize);
            detections = detect(session, input, inputSize, image.size(), confidence, iou);
        }
        const auto end = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double, std::milli>(end - start).count();
        nlohmann::json record = {
            {"schema_version", 1},
            {"backend", "cpp_onnxruntime_cpu"},
            {"model", modelPath.filename().string()},
            {"input_filename", inputPath.filename().string()},
            {"prompts", labels},
            {"confidence_threshold", confidence},
            {"iou_threshold",
             contract && contract->endToEnd ? nlohmann::json(nullptr) : nlohmann::json(iou)},
            {"nms_applied", !(contract && contract->endToEnd)},
            {"image_width", image.cols},
            {"image_height", image.rows},
            {"box_format", "xyxy_original_image_pixels"},
            {"detection_count", detections.size()},
            {"pipeline_ms_excluding_model_load", elapsed},
            {"onnxruntime_version", Ort::GetVersionString()},
            {"contract", contract ? (contract->endToEnd ? "sigaida-yoloe26-e2e-seg-v1"
                                                        : "sigaida-yoloe26-raw-seg-v1")
                                  : "legacy_yolov8"},
            {"detections", nlohmann::json::array()}};
        std::cout << "Detections: " << detections.size() << '\n';
        for (const auto &d : detections) {
            const std::string label =
                labels.empty() ? "class " + std::to_string(d.classId) : labels.at(d.classId);
            record["detections"].push_back(
                {{"label", label},
                 {"class_id", d.classId},
                 {"confidence", d.confidence},
                 {"box_xyxy", {d.box.x, d.box.y, d.box.x + d.box.width, d.box.y + d.box.height}}});
            std::cout << "  " << label << " score " << d.confidence << '\n';
        }
        drawDetections(image, detections, labels);
        makeParent(outputPath);
        if (!cv::imwrite(outputPath.string(), image))
            throw std::runtime_error("Could not save annotated photo");
        if (!jsonPath.empty()) {
            makeParent(jsonPath);
            std::ofstream output(jsonPath);
            output << record.dump(2) << '\n';
            output.close();
            if (!output)
                throw std::runtime_error("Could not save JSON results");
        }
        std::cout << "Saved: " << outputPath << '\n';
    } catch (const std::exception &error) {
        std::cerr << "Detection error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
