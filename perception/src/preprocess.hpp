#pragma once

#include <opencv2/core.hpp>
#include <vector>

struct PreparedImage {
    std::vector<float> pixels; // Owning RGB float32 CHW buffer, normalized to [0, 1].
    cv::Size originalSize;
    double scale;
    int left;
    int top;
};

// Ultralytics LetterBox(auto=False): centered 114 padding, linear resize to 640x640.
// Carries the actual scale/padding so detection boxes can be mapped back consistently.
PreparedImage preprocessRgbChw(const cv::Mat &bgr);
