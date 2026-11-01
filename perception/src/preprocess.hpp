#pragma once

#include <opencv2/core.hpp>

#include <vector>

// Resize a BGR 8-bit image, convert to RGB floats in [0, 1], and pack as CHW.
// Returns an owning buffer of 3 * width * height floats. No letterbox padding is added.
std::vector<float> preprocessRgbChw(const cv::Mat &bgr, cv::Size size);
