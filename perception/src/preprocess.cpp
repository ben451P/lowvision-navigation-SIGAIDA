#include "preprocess.hpp"

#include <opencv2/imgproc.hpp>

#include <stdexcept>

std::vector<float> preprocessRgbChw(const cv::Mat &bgr, cv::Size size) {
    // cv::imread(..., IMREAD_COLOR) supplies this three-channel, 8-bit BGR format.
    if (bgr.empty() || bgr.type() != CV_8UC3 || size.width <= 0 || size.height <= 0)
        throw std::invalid_argument("Expected a nonempty BGR image and positive input size");

    cv::Mat resized, rgb, normalized;
    // Stretch to the requested size without padding; detector.cpp reverses this resize
    // using separate horizontal and vertical scales when restoring box coordinates.
    cv::resize(bgr, resized, size);
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    // Convert 0..255 bytes into 0..1 floats, without mean/std normalization.
    rgb.convertTo(normalized, CV_32FC3, 1.0 / 255.0);

    const size_t pixels = static_cast<size_t>(size.width) * size.height;
    std::vector<float> chw(3 * pixels);
    // Each Mat is a view into one section of the vector, not a separate pixel buffer.
    // split writes all R pixels, then all G pixels, then all B pixels directly into chw.
    std::vector<cv::Mat> planes;
    for (int channel = 0; channel < 3; ++channel)
        planes.emplace_back(size.height, size.width, CV_32F, chw.data() + channel * pixels);
    cv::split(normalized, planes);
    return chw;
}
