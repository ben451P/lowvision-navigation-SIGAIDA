#include "preprocess.hpp"

#include <opencv2/imgproc.hpp>

#include <stdexcept>

std::vector<float> preprocessRgbChw(const cv::Mat &bgr, cv::Size size) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || size.width <= 0 || size.height <= 0)
        throw std::invalid_argument("Expected a nonempty BGR image and positive input size");

    cv::Mat resized, rgb, normalized;
    cv::resize(bgr, resized, size);
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(normalized, CV_32FC3, 1.0 / 255.0);

    const size_t pixels = static_cast<size_t>(size.width) * size.height;
    std::vector<float> chw(3 * pixels);
    std::vector<cv::Mat> planes;
    for (int channel = 0; channel < 3; ++channel)
        planes.emplace_back(size.height, size.width, CV_32F, chw.data() + channel * pixels);
    cv::split(normalized, planes);
    return chw;
}
