// pipeline.hpp -- image -> preprocess -> ORT -> detections -> result.png
// Drop next to detect.hpp. Uses the Ort::Session you already create in main().
#pragma once
#include "detect.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>  // imread, imwrite
#include <opencv2/imgproc.hpp> 
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>

// PLACEHOLDER preprocessing: swap in your team's version if it differs.
// resize -> BGR->RGB -> uint8->float -> /255 -> HWC->CHW
inline std::vector<float> preprocess(const cv::Mat& bgr, int inW, int inH) {
    cv::Mat resized, rgb, f;
    cv::resize(bgr, resized, cv::Size(inW, inH));
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(f, CV_32FC3, 1.0 / 255.0);

    std::vector<float> chw(static_cast<size_t>(3) * inH * inW);
    std::vector<cv::Mat> planes(3);
    for (int c = 0; c < 3; ++c)  // each plane points into chw, so split() writes straight into it
        planes[c] = cv::Mat(inH, inW, CV_32F, chw.data() + static_cast<size_t>(c) * inH * inW);
    cv::split(f, planes);
    return chw;
}

inline int runDetection(Ort::Session& session, const std::string& imagePath,
                        const std::string& outputPath) {
    cv::Mat img = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Could not load image: " << imagePath << "\n";
        return 1;
    }

    // Read the model's expected input size: shape is [1, 3, H, W]. Dynamic dims show up as -1.
    auto shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    int inH = (shape.size() == 4 && shape[2] > 0) ? static_cast<int>(shape[2]) : 640;
    int inW = (shape.size() == 4 && shape[3] > 0) ? static_cast<int>(shape[3]) : 640;

    std::vector<float> input = preprocess(img, inW, inH);
    auto dets = detect(session, input, inW, inH, img.cols, img.rows);

    std::cout << "Detections: " << dets.size() << "\n";
    for (const auto& d : dets)
        std::cout << "  class " << d.classId << "  conf " << d.conf << "  box ["
                  << d.box.x << "," << d.box.y << "," << d.box.width << "," << d.box.height << "]\n";

    drawDetections(img, dets);  // pass a vector<string> of class names as 3rd arg for real labels
    if (!cv::imwrite(outputPath, img)) {
        std::cerr << "Could not save image: " << outputPath << "\n";
        return 1;
    }
    std::cout << "Saved " << img.cols << "x" << img.rows << " result image to " << outputPath << "\n";
    return 0;
}
