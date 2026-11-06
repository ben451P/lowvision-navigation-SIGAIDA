#pragma once

#include <opencv2/core.hpp>
#include <vector>

struct PreparedImage {
    std::vector<float> pixels; // Owning RGB float32 CHW buffer, normalized to [0, 1].
    cv::Size originalSize;
    double scale;
    int left;
    int top;
    cv::Size resizedSize; // Actual content dimensions before padding, including resize rounding.
};

// Ultralytics LetterBox(auto=False): centered 114 padding, linear resize to 640x640.
// Carries the actual scale, padding, and content size for box and mask coordinate reversal.
PreparedImage preprocessRgbChw(const cv::Mat &bgr);
