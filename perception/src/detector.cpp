// Purpose: provide the shared YOLOE detection and drawing functions.
// Validate the model, run ONNX inference, decode boxes into original-image pixels,
// reconstruct instance masks, and draw boxes with class names/confidence.
// detect_camera.cpp and detect_image.cpp call these functions for camera frames
// and saved images. This file does not open a camera or manage display windows.
#include "detector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace {
void checkTensor(const Ort::Value &tensor, const std::vector<int64_t> &shape) {
    if (!tensor.IsTensor())
        throw std::runtime_error("Expected a YOLOE tensor output");
    const auto info = tensor.GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || info.GetShape() != shape)
        throw std::runtime_error("Unexpected YOLOE output shape or type");
    const float *values = tensor.GetTensorData<float>();
    for (size_t i = 0; i < info.GetElementCount(); ++i)
        if (!std::isfinite(values[i]))
            throw std::runtime_error("Non-finite YOLOE output");
}

void checkInput(const PreparedImage &input) {
    if (input.pixels.size() != 3 * 640 * 640 || input.originalSize.width <= 0 ||
        input.originalSize.height <= 0 || !std::isfinite(input.scale) || input.scale <= 0 ||
        input.left < 0 || input.left >= 640 || input.top < 0 || input.top >= 640 ||
        input.resizedSize.width <= 0 || input.resizedSize.width > 640 ||
        input.resizedSize.height <= 0 || input.resizedSize.height > 640 ||
        input.left != (640 - input.resizedSize.width) / 2 ||
        input.top != (640 - input.resizedSize.height) / 2)
        throw std::invalid_argument("Invalid YOLOE input buffer or letterbox transform");
}

cv::Mat reconstructMask(const float *coefficients, const float *prototypes,
                        const PreparedImage &input, const cv::Rect &crop) {
    cv::Mat logits = cv::Mat::zeros(160, 160, CV_32F);
    float *values = logits.ptr<float>();
    for (int k = 0; k < 32; ++k) {
        if (coefficients[k] == 0)
            continue;
        for (int p = 0; p < 160 * 160; ++p)
            values[p] += coefficients[k] * prototypes[k * 160 * 160 + p];
    }
    for (int p = 0; p < 160 * 160; ++p)
        if (!std::isfinite(values[p]))
            throw std::runtime_error("Non-finite reconstructed YOLOE mask");

    // Prototypes are 1/4 input resolution. Upsample only enough to crop the actual
    // letterbox boundaries on whole pixels, matching the pinned native-mask path.
    int factor = 1;
    while ((input.left * factor) % 4 || (input.top * factor) % 4 ||
           (input.resizedSize.width * factor) % 4 || (input.resizedSize.height * factor) % 4)
        factor *= 2;
    cv::Mat working = logits;
    if (factor > 1)
        cv::resize(logits, working, cv::Size(160 * factor, 160 * factor), 0, 0, cv::INTER_LINEAR);
    const cv::Rect content(input.left * factor / 4, input.top * factor / 4,
                           input.resizedSize.width * factor / 4,
                           input.resizedSize.height * factor / 4);
    cv::Mat restored;
    cv::resize(working(content), restored, input.originalSize, 0, 0, cv::INTER_LINEAR);

    cv::Mat mask = cv::Mat::zeros(input.originalSize, CV_8UC1);
    for (int y = 0; y < mask.rows; ++y) {
        const float *source = restored.ptr<float>(y);
        uchar *destination = mask.ptr<uchar>(y);
        for (int x = 0; x < mask.cols; ++x) {
            if (!std::isfinite(source[x]))
                throw std::runtime_error("Non-finite resized YOLOE mask");
            if (x >= crop.x && x < crop.x + crop.width && y >= crop.y && y < crop.y + crop.height &&
                source[x] > 0)
                destination[x] = 255;
        }
    }
    return mask;
}
} // namespace

const std::vector<std::string> &yoloeClassNames() {
    static const std::vector<std::string> names{
        "person",    "chair",        "table",      "door",         "towel",   "backpack",
        "stairs",    "curb",         "pole",       "bicycle",      "car",     "crosswalk",
        "trash can", "traffic cone", "elevator",   "water bottle", "phone",   "keys",
        "wallet",    "mug",          "eyeglasses", "shoes",        "umbrella"};
    return names;
}

std::vector<std::string> validateYoloeModel(Ort::Session &session) {
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 2)
        throw std::runtime_error("Expected one YOLOE input and two segmentation outputs");
    Ort::AllocatorWithDefaultOptions allocator;
    const auto check = [&](bool isInput, size_t index, const char *name,
                           const std::vector<int64_t> &shape) {
        auto actualName = isInput ? session.GetInputNameAllocated(index, allocator)
                                  : session.GetOutputNameAllocated(index, allocator);
        auto type = isInput ? session.GetInputTypeInfo(index) : session.GetOutputTypeInfo(index);
        const auto info = type.GetTensorTypeAndShapeInfo();
        if (std::string(actualName.get()) != name ||
            info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            info.GetShape() != shape)
            throw std::runtime_error(std::string("Unexpected YOLOE tensor contract: ") + name);
    };
    check(true, 0, "images", {1, 3, 640, 640});
    check(false, 0, "output0", {1, 300, 38});
    check(false, 1, "output1", {1, 32, 160, 160});
    const auto metadata = session.GetModelMetadata();
    const auto requireMetadata = [&](const char *key, const std::string &expected) {
        auto value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
        if (!value || value.get() != expected)
            throw std::runtime_error(std::string("Unexpected YOLOE metadata: ") + key +
                                     "; use the validated SIGAIDA export");
    };
    requireMetadata("task", "segment");
    requireMetadata("version", "8.4.189");
    requireMetadata("end2end", "True");
    // Accept only the two known ordered SIGAIDA vocabularies. No global mutable
    // label list: different sessions may load different supported exports.
    auto actualNames = metadata.LookupCustomMetadataMapAllocated("names", allocator);
    for (size_t count : {size_t{23}, size_t{15}}) {
        std::vector<std::string> classes(yoloeClassNames().begin(), yoloeClassNames().begin() + count);
        std::string names = "{";
        for (size_t i = 0; i < classes.size(); ++i) {
            if (i) names += ", ";
            names += std::to_string(i) + ": '" + classes[i] + "'";
        }
        if (actualNames && actualNames.get() == names + "}") return classes;
    }
    throw std::runtime_error("Unexpected YOLOE metadata: names; use a supported SIGAIDA export");
}

std::vector<Detection> decodeYoloeDetections(const Ort::Value &predictions,
                                             const Ort::Value &prototypes,
                                             const PreparedImage &input,
                                             float confidenceThreshold, size_t classCount) {
    checkInput(input);
    if (classCount != 15 && classCount != 23)
        throw std::invalid_argument("Unsupported YOLOE vocabulary size");
    if (!std::isfinite(confidenceThreshold) || confidenceThreshold < 0 || confidenceThreshold > 1)
        throw std::invalid_argument("Confidence threshold must be in [0, 1]");
    checkTensor(predictions, {1, 300, 38});
    checkTensor(prototypes, {1, 32, 160, 160});
    const float *rows = predictions.GetTensorData<float>();
    std::vector<Detection> detections;
    for (size_t i = 0; i < 300; ++i) {
        const float *row = rows + i * 38;
        const float score = row[4];
        if (score < 0 || score > 1)
            throw std::runtime_error("YOLOE confidence is outside [0, 1]");
        if (score <= confidenceThreshold)
            continue;
        if (row[5] != std::floor(row[5]) || row[5] < 0 || row[5] >= classCount)
            throw std::runtime_error("Invalid YOLOE class ID");
        const auto restore = [&](float coordinate, int padding, int extent) {
            return static_cast<float>(
                std::clamp((static_cast<double>(coordinate) - padding) / input.scale, 0.0,
                           static_cast<double>(extent)));
        };
        const float x1 = restore(row[0], input.left, input.originalSize.width);
        const float y1 = restore(row[1], input.top, input.originalSize.height);
        const float x2 = restore(row[2], input.left, input.originalSize.width);
        const float y2 = restore(row[3], input.top, input.originalSize.height);
        if (x2 <= x1 || y2 <= y1)
            continue;
        // Use the original restored endpoints so float width subtraction/addition
        // cannot move a half-open crop boundary across an integer pixel.
        const int left = static_cast<int>(std::ceil(x1));
        const int top = static_cast<int>(std::ceil(y1));
        const cv::Rect crop(left, top, static_cast<int>(std::ceil(x2)) - left,
                            static_cast<int>(std::ceil(y2)) - top);
        auto mask = reconstructMask(row + 6, prototypes.GetTensorData<float>(), input, crop);
        detections.push_back({{x1, y1, x2 - x1, y2 - y1}, score, static_cast<int>(row[5]), mask});
    }
    return detections;
}

std::vector<Detection> detect(Ort::Session &session, PreparedImage &input,
                              float confidenceThreshold, double *inferenceMs) {
    checkInput(input);
    const auto classes = validateYoloeModel(session);
    const std::vector<int64_t> shape{1, 3, 640, 640};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    // Tensor wraps input storage, which remains alive throughout the synchronous call.
    auto tensor =
        Ort::Value::CreateTensor(memory, input.pixels.data(), input.pixels.size() * sizeof(float),
                                 shape.data(), shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    const char *inputNames[]{"images"};
    const char *outputNames[]{"output0", "output1"};
    const auto inferenceStart = std::chrono::steady_clock::now();
    auto outputs = session.Run(Ort::RunOptions{nullptr}, inputNames, &tensor, 1, outputNames, 2);
    if (inferenceMs)
        *inferenceMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                 inferenceStart)
                           .count();
    return decodeYoloeDetections(outputs[0], outputs[1], input, confidenceThreshold, classes.size());
}

// Draw boxes and labels onto an image.
void drawDetections(cv::Mat &image, const std::vector<Detection> &detections,
                    const std::vector<std::string> &classNames) {
    for (const auto &detection : detections) {
        const cv::Rect box = detection.box;
        // Drawing modifies the caller's image. OpenCV colors are BGR, so this is green.
        cv::rectangle(image, box, cv::Scalar(0, 255, 0), 2);
        // Labels must use the same class ordering as the model; fall back to numeric IDs.
        const std::string name =
            detection.classId >= 0 && static_cast<size_t>(detection.classId) < classNames.size()
                ? classNames[detection.classId]
                : "class " + std::to_string(detection.classId);
        char label[64];
        std::snprintf(label, sizeof(label), "%s %.2f", name.c_str(), detection.confidence);
        int baseline = 0;
        const cv::Size textSize =
            cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        // Reserve space above the text baseline so its background starts at or below y=0.
        const int y = std::max(box.y, textSize.height + 4);
        cv::rectangle(
            image,
            cv::Rect(box.x, y - textSize.height - 4, textSize.width + 4, textSize.height + 4),
            cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(image, label, cv::Point(box.x + 2, y - 3), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 0, 0), 1);
    }
}
