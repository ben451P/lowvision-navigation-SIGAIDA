// Purpose: convert a BGR image into the model's 640x640 RGB float32 CHW input.
// Preserve aspect ratio with letterboxing and retain scale/padding so detections
// can be mapped back to the original image. Shared by image and camera inference.
#include "preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace {
// Python round uses ties-to-even. std::round uses ties-away-from-zero.
int roundEven(double value) {
    const double lower = std::floor(value);
    const double fraction = value - lower;
    return static_cast<int>(
        lower + (fraction > 0.5 || (fraction == 0.5 && static_cast<int>(lower) % 2 != 0)));
}
} // namespace

PreparedImage preprocessRgbChw(const cv::Mat &bgr) {
    // Expect a decoded image with three 8-bit channels in OpenCV's BGR order.
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::invalid_argument("Expected a nonempty 8-bit BGR image");

    // Use one scale for both dimensions so the image fits within 640x640 without stretching.
    // Match Python's rounding and keep at least one pixel on each axis.
    const double scale = std::min(640.0 / bgr.cols, 640.0 / bgr.rows);
    const cv::Size resizedSize(std::max(1, roundEven(bgr.cols * scale)),
                               std::max(1, roundEven(bgr.rows * scale)));

    // Center the resized image. Odd padding puts the extra pixel on the right or bottom.
    const int left = (640 - resizedSize.width) / 2;
    const int top = (640 - resizedSize.height) / 2;
    cv::Mat resized, padded, rgb, normalized;
    cv::resize(bgr, resized, resizedSize, 0, 0, cv::INTER_LINEAR);
    // Fill the border with gray (114 in each channel), matching the reference preprocessing.
    cv::copyMakeBorder(resized, padded, top, 640 - resizedSize.height - top, left,
                       640 - resizedSize.width - left, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));

    // Put channels in model order and scale 8-bit values from [0, 255] to floats in [0, 1].
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(normalized, CV_32FC3, 1.0 / 255.0);

    // Keep the resize and padding values so the decoder can map boxes and masks back.
    PreparedImage result{
        std::vector<float>(3 * 640 * 640), bgr.size(), scale, left, top, resizedSize};

    // Point each OpenCV plane at its section of the buffer. Splitting into these planes
    // writes all red values, then green, then blue. This is CHW (channels, height, width).
    std::vector<cv::Mat> planes;
    for (int channel = 0; channel < 3; ++channel)
        planes.emplace_back(640, 640, CV_32F, result.pixels.data() + channel * 640 * 640);
    cv::split(normalized, planes);

    // detect() wraps the pixel buffer as an ONNX input tensor with shape [1, 3, 640, 640].
    return result;
}
