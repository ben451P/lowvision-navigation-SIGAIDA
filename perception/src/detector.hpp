#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include <string>
#include <vector>

struct Detection {
    cv::Rect box; // Top-left x, y, width, height in original-image pixels.
    float confidence; // Highest class score for the retained candidate.
    int classId; // Zero-based index in the model's class ordering.
};

// Provisional parser for a single float32 YOLOv8-style [1, 4 + classes, candidates] output.
// Runs inference and returns detections
// inputData must contain RGB float32 CHW pixels for inputSize, using a plain resize.
// originalSize restores box coordinates. Low scores and overlapping boxes are removed;
// nmsThreshold is an IoU threshold applied across all classes.
std::vector<Detection> detect(Ort::Session &session, std::vector<float> &inputData,
                              cv::Size inputSize, cv::Size originalSize,
                              float confidenceThreshold = 0.4f, float nmsThreshold = 0.45f);

// Draw boxes and labels onto an image.
// Modifies image in place; missing class names fall back to "class <ID>" labels.
void drawDetections(cv::Mat &image, const std::vector<Detection> &detections,
                    const std::vector<std::string> &classNames = {});
