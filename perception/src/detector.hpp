#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include <string>
#include <vector>

struct Detection {
    cv::Rect box; // Original image coordinates.
    float confidence;
    int classId;
};

// Provisional parser for a single float32 YOLOv8-style [1, 4 + classes, candidates] output.
std::vector<Detection> detect(Ort::Session &session, std::vector<float> &inputData,
                              cv::Size inputSize, cv::Size originalSize,
                              float confidenceThreshold = 0.4f, float nmsThreshold = 0.45f);

void drawDetections(cv::Mat &image, const std::vector<Detection> &detections,
                    const std::vector<std::string> &classNames = {});
