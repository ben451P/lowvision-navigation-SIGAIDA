#include "yoloe_detector.hpp"
#include "preprocess.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <regex>
#include <stdexcept>

namespace {
constexpr auto contractVersion = "sigaida-yoloe26-raw-seg-v1";

void validateThresholds(float confidence, float iou) {
    if (!std::isfinite(confidence) || confidence <= 0 || confidence > 1 || !std::isfinite(iou) ||
        iou <= 0 || iou > 1)
        throw std::invalid_argument("Confidence and IoU must be greater than 0 and at most 1");
}

struct Candidate {
    cv::Rect2f box;
    float score;
    int classId;
};
} // namespace

std::optional<YoloeContract> readYoloeContract(Ort::Session &session) {
    Ort::AllocatorWithDefaultOptions allocator;
    auto metadata = session.GetModelMetadata();
    auto value = metadata.LookupCustomMetadataMapAllocated("sigaida_contract", allocator);
    YoloeContract contract;
    if (!value) {
        const auto lookup = [&](const char *key) {
            auto item = metadata.LookupCustomMetadataMapAllocated(key, allocator);
            return item ? std::string(item.get()) : std::string{};
        };
        if (lookup("end2end") != "True")
            return std::nullopt;
        if (lookup("version") != "8.4.189" || lookup("task") != "segment")
            throw std::runtime_error("Expected the team's Ultralytics 8.4.189 segmentation export");
        contract = {{640, 640}, {"person", "chair", "table", "door", "towel", "backpack"},
                    32,         "images",
                    "output0",  true};
        // Ultralytics stores names as a Python dict string. Match only the expected
        // mapping; never evaluate arbitrary metadata or infer labels from tensor size.
        std::string pattern = R"(^\s*\{\s*)";
        for (size_t i = 0; i < contract.labels.size(); ++i) {
            if (i)
                pattern += R"(\s*,\s*)";
            pattern += std::to_string(i) + R"(\s*:\s*['"])" + contract.labels[i] + R"(['"])";
        }
        pattern += R"(\s*\}\s*$)";
        if (!std::regex_match(lookup("names"), std::regex(pattern)))
            throw std::runtime_error("Model class metadata must be "
                                     "person,chair,table,door,towel,backpack in that order");
    } else {
        const auto data = nlohmann::json::parse(value.get());
        if (data.at("version") != contractVersion || data.at("layout") != "BCN_xywh_scores_masks" ||
            data.at("preprocess") != "letterbox_rgb_chw_float01" ||
            data.at("ultralytics_version") != "8.4.183")
            throw std::runtime_error(
                "Unsupported YOLOE contract; re-export with tools/export_yoloe.py");
        contract.labels = data.at("labels").get<std::vector<std::string>>();
        contract.maskChannels = data.at("mask_channels").get<int>();
        const int size = data.at("image_size").get<int>();
        contract.inputSize = cv::Size(size, size);
        contract.inputName = data.at("input_name").get<std::string>();
        contract.outputName = data.at("output_name").get<std::string>();
        if (size < 32 || size > 2048 || size % 32 || contract.labels.empty() ||
            contract.labels.size() > 512 || contract.maskChannels != 32 ||
            contract.inputName != "images" || contract.outputName != "output0")
            throw std::runtime_error("Invalid YOLOE contract values");
        for (const auto &label : contract.labels)
            if (label.empty())
                throw std::runtime_error("Model contains an empty object label");
    }
    const int size = contract.inputSize.width;
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 2)
        throw std::runtime_error("Expected one YOLOE image input and two segmentation outputs");
    const auto inputName = session.GetInputNameAllocated(0, allocator);
    const auto outputName = session.GetOutputNameAllocated(0, allocator);
    const auto maskName = session.GetOutputNameAllocated(1, allocator);
    if (contract.inputName != inputName.get() || contract.outputName != outputName.get() ||
        std::string(maskName.get()) != "output1")
        throw std::runtime_error("ONNX tensor names do not match the export contract");
    // Keep TypeInfo owners alive while their tensor views are accessed.
    auto inputType = session.GetInputTypeInfo(0);
    auto inputInfo = inputType.GetTensorTypeAndShapeInfo();
    auto outputType = session.GetOutputTypeInfo(0);
    auto outputInfo = outputType.GetTensorTypeAndShapeInfo();
    auto maskType = session.GetOutputTypeInfo(1);
    auto maskInfo = maskType.GetTensorTypeAndShapeInfo();
    const auto shape = outputInfo.GetShape();
    const int64_t fields = 4 + static_cast<int64_t>(contract.labels.size()) + 32;
    const int64_t candidates =
        (size / 8) * (size / 8) + (size / 16) * (size / 16) + (size / 32) * (size / 32);
    if (inputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        inputInfo.GetShape() != std::vector<int64_t>{1, 3, size, size} ||
        outputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        shape != (contract.endToEnd ? std::vector<int64_t>{1, 300, 38}
                                    : std::vector<int64_t>{1, fields, candidates}) ||
        maskInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        maskInfo.GetShape() != std::vector<int64_t>{1, 32, size / 4, size / 4})
        throw std::runtime_error("ONNX tensor shapes/types do not match the export contract");
    return contract;
}

LetterboxInput preprocessYoloe(const cv::Mat &image, cv::Size inputSize) {
    if (image.empty() || image.type() != CV_8UC3 || inputSize.width <= 0 || inputSize.height <= 0)
        throw std::invalid_argument("Expected a nonempty BGR image and positive model size");
    const double ratio = std::min(static_cast<double>(inputSize.width) / image.cols,
                                  static_cast<double>(inputSize.height) / image.rows);
    // nearbyint uses round-to-even, matching Python round() in Ultralytics LetterBox.
    const cv::Size resizedSize(std::max(1, static_cast<int>(std::nearbyint(image.cols * ratio))),
                               std::max(1, static_cast<int>(std::nearbyint(image.rows * ratio))));
    const int left = (inputSize.width - resizedSize.width) / 2;
    const int top = (inputSize.height - resizedSize.height) / 2;
    cv::Mat resized, padded;
    cv::resize(image, resized, resizedSize, 0, 0, cv::INTER_LINEAR);
    cv::copyMakeBorder(resized, padded, top, inputSize.height - resizedSize.height - top, left,
                       inputSize.width - resizedSize.width - left, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
    return {preprocessRgbChw(padded, inputSize), image.size(), inputSize, resizedSize, left, top};
}

std::vector<Detection> decodeYoloe(std::span<const float> output, const std::vector<int64_t> &shape,
                                   const YoloeContract &contract, const LetterboxInput &input,
                                   float confidence, float iou) {
    validateThresholds(confidence, iou);
    const size_t classes = contract.labels.size();
    if (classes == 0 || classes > 512 || contract.maskChannels != 32 || shape.size() != 3 ||
        shape[0] != 1 || shape[1] != static_cast<int64_t>(4 + classes + 32) || shape[2] <= 0 ||
        shape[2] > 100000 || input.originalSize.width <= 0 || input.originalSize.height <= 0 ||
        input.resizedSize.width <= 0 || input.resizedSize.height <= 0)
        throw std::runtime_error("Invalid YOLOE output shape or image geometry");
    const size_t count = static_cast<size_t>(shape[2]);
    if (output.size() != static_cast<size_t>(shape[1]) * count)
        throw std::runtime_error("YOLOE output buffer size does not match tensor shape");
    std::vector<Candidate> candidates;
    for (size_t index = 0; index < count; ++index) {
        int bestClass = 0;
        float score = 0;
        for (size_t cls = 0; cls < classes; ++cls) {
            const float value = output[(4 + cls) * count + index];
            if (std::isfinite(value) && value <= 1 && value > score) {
                score = value;
                bestClass = static_cast<int>(cls);
            }
        }
        if (score <= confidence)
            continue;
        const float cx = output[index], cy = output[count + index];
        const float width = output[2 * count + index], height = output[3 * count + index];
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(width) ||
            !std::isfinite(height) || width <= 0 || height <= 0 || std::abs(cx) > 1e7 ||
            std::abs(cy) > 1e7 || width > 1e7 || height > 1e7)
            continue;
        candidates.push_back(
            {cv::Rect2f(cx - width / 2, cy - height / 2, width, height), score, bestClass});
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const auto &a, const auto &b) { return a.score > b.score; });
    if (candidates.size() > 30000)
        candidates.resize(30000);
    std::vector<Candidate> kept;
    for (const auto &candidate : candidates) {
        bool duplicate = false;
        for (const auto &previous : kept) {
            if (candidate.classId != previous.classId)
                continue;
            const float intersection = (candidate.box & previous.box).area();
            const float unionArea = candidate.box.area() + previous.box.area() - intersection;
            if (intersection / (unionArea + 1e-7f) > iou) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate)
            kept.push_back(candidate);
        if (kept.size() == 300)
            break;
    }
    std::vector<Detection> detections;
    const float scaleX = static_cast<float>(input.resizedSize.width) / input.originalSize.width;
    const float scaleY = static_cast<float>(input.resizedSize.height) / input.originalSize.height;
    for (const auto &candidate : kept) {
        const auto &box = candidate.box;
        const auto restoreX = [&](float x) {
            return std::clamp((x - input.left) / scaleX, 0.0f,
                              static_cast<float>(input.originalSize.width));
        };
        const auto restoreY = [&](float y) {
            return std::clamp((y - input.top) / scaleY, 0.0f,
                              static_cast<float>(input.originalSize.height));
        };
        const int left = static_cast<int>(std::floor(restoreX(box.x)));
        const int top = static_cast<int>(std::floor(restoreY(box.y)));
        const int right = static_cast<int>(std::ceil(restoreX(box.x + box.width)));
        const int bottom = static_cast<int>(std::ceil(restoreY(box.y + box.height)));
        if (right > left && bottom > top)
            detections.push_back({cv::Rect(left, top, right - left, bottom - top), candidate.score,
                                  candidate.classId});
    }
    return detections;
}

std::vector<Detection> decodeYoloeEndToEnd(std::span<const float> output,
                                           const std::vector<int64_t> &shape,
                                           const YoloeContract &contract,
                                           const LetterboxInput &input, float confidence) {
    validateThresholds(confidence, 0.7f);
    if (!contract.endToEnd || contract.labels.size() != 6 || contract.maskChannels != 32 ||
        shape != std::vector<int64_t>{1, 300, 38} || output.size() != 300 * 38 ||
        input.originalSize.width <= 0 || input.originalSize.height <= 0 ||
        input.resizedSize.width <= 0 || input.resizedSize.height <= 0)
        throw std::runtime_error("Invalid NMS-free YOLOE output shape or image geometry");
    std::vector<Detection> detections;
    const float scaleX = static_cast<float>(input.resizedSize.width) / input.originalSize.width;
    const float scaleY = static_cast<float>(input.resizedSize.height) / input.originalSize.height;
    for (size_t row = 0; row < 300; ++row) {
        const auto values = output.subspan(row * 38, 6);
        if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
            continue;
        const float score = values[4], classId = values[5];
        if (score <= confidence || score > 1 || classId < 0 || classId >= 6 ||
            std::floor(classId) != classId || values[2] <= values[0] || values[3] <= values[1])
            continue;
        const auto x = [&](float value) {
            return std::clamp((value - input.left) / scaleX, 0.0f,
                              static_cast<float>(input.originalSize.width));
        };
        const auto y = [&](float value) {
            return std::clamp((value - input.top) / scaleY, 0.0f,
                              static_cast<float>(input.originalSize.height));
        };
        const int left = static_cast<int>(std::floor(x(values[0])));
        const int top = static_cast<int>(std::floor(y(values[1])));
        const int right = static_cast<int>(std::ceil(x(values[2])));
        const int bottom = static_cast<int>(std::ceil(y(values[3])));
        if (right > left && bottom > top)
            detections.push_back({cv::Rect(left, top, right - left, bottom - top), score,
                                  static_cast<int>(classId)});
    }
    return detections;
}

std::vector<Detection> detectYoloe(Ort::Session &session, const cv::Mat &image,
                                   const YoloeContract &contract, float confidence, float iou) {
    validateThresholds(confidence, iou);
    auto input = preprocessYoloe(image, contract.inputSize);
    const std::vector<int64_t> shape{1, 3, contract.inputSize.height, contract.inputSize.width};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, input.tensor.data(), input.tensor.size(),
                                                  shape.data(), shape.size());
    const char *inputs[]{contract.inputName.c_str()};
    const char *outputs[]{contract.outputName.c_str()};
    // Only request boxes/scores; the mask prototype output is not needed for this demo.
    auto values = session.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
    auto info = values[0].GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Expected float32 YOLOE predictions");
    if (contract.endToEnd)
        return decodeYoloeEndToEnd({values[0].GetTensorData<float>(), info.GetElementCount()},
                                   info.GetShape(), contract, input, confidence);
    return decodeYoloe({values[0].GetTensorData<float>(), info.GetElementCount()}, info.GetShape(),
                       contract, input, confidence, iou);
}
