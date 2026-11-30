#pragma once

#include "preprocess.hpp"
#include <onnxruntime_cxx_api.h>
#include <string>
#include <vector>

struct Detection {
    cv::Rect2f box; // Top-left x, y, width, height in original-image pixels.
    float confidence;
    int classId;
    cv::Mat mask; // Owning original-image CV_8UC1 mask: background 0, foreground 255.
};

// Ordered SIGAIDA vocabulary. validateYoloeModel checks model metadata against it.
const std::vector<std::string> &yoloeClassNames();
std::vector<std::string> validateYoloeModel(Ort::Session &session);

// Decode [1,300,38] xyxy/confidence/class/mask rows and validate [1,32,160,160]
// prototypes. Returns one binary mask per retained detection, including empty masks.
// NMS-free predictions need no extra NMS.
std::vector<Detection> decodeYoloeDetections(const Ort::Value &predictions,
                                             const Ort::Value &prototypes,
                                             const PreparedImage &input,
                                             float confidenceThreshold = 0.25f,
                                             size_t classCount = 23);

// Optionally report session.Run duration in milliseconds; decoding is not included.
// Session must pass validateYoloeModel before inference. Input storage stays alive during Run.
std::vector<Detection> detect(Ort::Session &session, PreparedImage &input,
                              float confidenceThreshold = 0.25f, double *inferenceMs = nullptr);

void drawDetections(cv::Mat &image, const std::vector<Detection> &detections,
                    const std::vector<std::string> &classNames = {});
