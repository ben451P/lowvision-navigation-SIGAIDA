#pragma once

#include "detector.hpp"

#include <optional>
#include <span>

struct YoloeContract {
    cv::Size inputSize;
    std::vector<std::string> labels;
    int maskChannels;
    std::string inputName;
    std::string outputName;
};

struct LetterboxInput {
    std::vector<float> tensor;
    cv::Size originalSize;
    cv::Size inputSize;
    cv::Size resizedSize;
    int left;
    int top;
};

// Only accepts the versioned contract written by tools/export_yoloe.py.
// A missing marker returns nullopt, allowing the existing legacy detector path.
std::optional<YoloeContract> readYoloeContract(Ort::Session &session);
LetterboxInput preprocessYoloe(const cv::Mat &image, cv::Size inputSize);

// Raw one-to-many output [1, 4 + classes + maskChannels, candidates].
// The 32 mask coefficients are never interpreted as class scores.
std::vector<Detection> decodeYoloe(std::span<const float> output, const std::vector<int64_t> &shape,
                                   const YoloeContract &contract, const LetterboxInput &input,
                                   float confidence = 0.25f, float iou = 0.7f);
std::vector<Detection> detectYoloe(Ort::Session &session, const cv::Mat &image,
                                   const YoloeContract &contract, float confidence = 0.25f,
                                   float iou = 0.7f);
