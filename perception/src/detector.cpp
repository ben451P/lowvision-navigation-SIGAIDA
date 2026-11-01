#include "detector.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>

// Run inference and turn raw model predictions into boxes in original-image coordinates.
// This parser assumes YOLOv8-style output; the two-output YOLOE segmentation export
// and the image-to-image darkening smoke model require different postprocessing.
std::vector<Detection> detect(Ort::Session &session, std::vector<float> &inputData,
                              cv::Size inputSize, cv::Size originalSize, float confidenceThreshold,
                              float nmsThreshold) {

    // Reject incompatible session counts and buffers before wrapping the input memory.
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
        throw std::runtime_error("Expected one detector input and one output");
    if (inputSize.width <= 0 || inputSize.height <= 0 || originalSize.width <= 0 ||
        originalSize.height <= 0 ||
        inputData.size() != static_cast<size_t>(3) * inputSize.width * inputSize.height)
        throw std::invalid_argument("Invalid detector image or input tensor size");

    // NCHW: one image, three RGB channels, then height and width.
    // CreateTensor wraps inputData without copying it; keep the vector alive through Run().
    const std::vector<int64_t> shape{1, 3, inputSize.height, inputSize.width};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(memory, inputData.data(), inputData.size(),
                                                       shape.data(), shape.size());

    // Discover names rather than hard-coding export-specific names such as "images".
    // The allocated name owners must outlive the raw pointers passed to Run().
    Ort::AllocatorWithDefaultOptions allocator;
    auto inputName = session.GetInputNameAllocated(0, allocator);
    auto outputName = session.GetOutputNameAllocated(0, allocator);
    const char *inputNames[]{inputName.get()};
    const char *outputNames[]{outputName.get()};
    auto outputs = session.Run(Ort::RunOptions{nullptr}, inputNames, &input, 1, outputNames, 1);

    // Expected layout: [batch=1, fields=4+class count, candidate count].
    // Fields 0..3 hold cx, cy, width, height in model-input pixels; the remaining
    // fields hold class scores. There is no separate objectness field here.
    auto outputInfo = outputs[0].GetTensorTypeAndShapeInfo();
    const auto outputShape = outputInfo.GetShape();
    if (outputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        outputShape.size() != 3 || outputShape[0] != 1 || outputShape[1] <= 4 ||
        outputShape[2] <= 0)
        throw std::runtime_error("Expected float32 detector output [1, 4 + classes, candidates]");
    const size_t fieldCount = static_cast<size_t>(outputShape[1]);
    const size_t candidateCount = static_cast<size_t>(outputShape[2]);

    // Check the buffer size before indexing; division avoids overflowing the product
    // in the first comparison. candidateCount has already been checked as positive.
    if (fieldCount > outputInfo.GetElementCount() / candidateCount ||
        outputInfo.GetElementCount() != fieldCount * candidateCount)
        throw std::runtime_error("Invalid detector output size");
    // This pointer borrows tensor storage owned by outputs, which stays alive below.
    const float *output = outputs[0].GetTensorData<float>();

    // Preprocessing uses plain resize, so x and y have independent scales.
    // Letterboxed inputs would also require reversing padding, which is not done here.
    const float scaleX = static_cast<float>(originalSize.width) / inputSize.width;
    const float scaleY = static_cast<float>(originalSize.height) / inputSize.height;
    
    // These parallel vectors use the same index for a box, its score, and its class.
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classes;
    for (size_t candidate = 0; candidate < candidateCount; ++candidate) {
        // Keep only the highest-scoring class for this candidate. Scores are used
        // directly: this parser does not apply sigmoid or multiply by objectness.
        int bestClass = 0;
        float bestScore = 0.0f;
        for (size_t field = 4; field < fieldCount; ++field) {
            // Flattened [fields, candidates]: each field occupies candidateCount floats.
            // For example, all cx values come first, followed by all cy values.
            const float score = output[field * candidateCount + candidate];
            if (score > bestScore) {
                bestScore = score;
                bestClass = static_cast<int>(field - 4);
            }
        }
        if (!std::isfinite(bestScore) || bestScore < confidenceThreshold)
            continue;

        // Read the four geometry fields for the same candidate, skipping invalid boxes.
        const float cx = output[candidate];
        const float cy = output[candidateCount + candidate];
        const float width = output[2 * candidateCount + candidate];
        const float height = output[3 * candidateCount + candidate];
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(width) ||
            !std::isfinite(height) || width <= 0 || height <= 0)
            continue;
        // Convert center-based geometry to OpenCV's top-left x, y, width, height.
        // Scale back to the source image; integer casts truncate fractional pixels.
        const cv::Rect box(static_cast<int>((cx - width / 2) * scaleX),
                           static_cast<int>((cy - height / 2) * scaleY),
                           static_cast<int>(width * scaleX), static_cast<int>(height * scaleY));
        // OpenCV's rectangle & operator computes intersection with the image bounds.
        const cv::Rect clipped = box & cv::Rect(0, 0, originalSize.width, originalSize.height);
        if (clipped.area() <= 0)
            continue;
        boxes.push_back(clipped);
        scores.push_back(bestScore);
        classes.push_back(bestClass);
    }

    // Greedy, class-agnostic non-maximum suppression.
    // Sort indices by descending score without rearranging the parallel vectors.
    // Class IDs are deliberately not compared: different classes can suppress each other.
    std::vector<size_t> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return scores[a] > scores[b]; });
    std::vector<size_t> kept;
    for (size_t candidate : order) {
        bool suppressed = false;
        for (size_t previous : kept) {
            // IoU (intersection over union) measures overlap from 0 to 1.
            // Suppress a candidate if it overlaps an already-kept stronger box too much.
            const float intersection =
                static_cast<float>((boxes[candidate] & boxes[previous]).area());
            const float unionArea =
                static_cast<float>(boxes[candidate].area() + boxes[previous].area()) - intersection;
            if (unionArea > 0 && intersection / unionArea > nmsThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed)
            kept.push_back(candidate);
    }

    // Package surviving predictions in descending score order for callers.
    std::vector<Detection> detections;
    for (size_t index : kept)
        detections.push_back({boxes[index], scores[index], classes[index]});
    return detections;
}

// Draw boxes and labels onto an image.
void drawDetections(cv::Mat &image, const std::vector<Detection> &detections,
                    const std::vector<std::string> &classNames) {
    for (const auto &detection : detections) {
        // Drawing modifies the caller's image. OpenCV colors are BGR, so this is green.
        cv::rectangle(image, detection.box, cv::Scalar(0, 255, 0), 2);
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
        const int y = std::max(detection.box.y, textSize.height + 4);
        cv::rectangle(image,
                      cv::Rect(detection.box.x, y - textSize.height - 4, textSize.width + 4,
                               textSize.height + 4),
                      cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(image, label, cv::Point(detection.box.x + 2, y - 3), cv::FONT_HERSHEY_SIMPLEX,
                    0.5, cv::Scalar(0, 0, 0), 1);
    }
}
