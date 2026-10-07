#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <iostream>

int main(int argc, char *argv[]) {
    if (argc != 3) return 1;
    const cv::Mat source = cv::imread(argv[1], cv::IMREAD_COLOR);
    const cv::Mat output = cv::imread(argv[2], cv::IMREAD_COLOR);
    if (source.empty() || output.empty() || output.size() != cv::Size(32, 32) ||
        output.type() != CV_8UC3) {
        std::cerr << "Missing image or unexpected output format\n";
        return 1;
    }

    cv::Mat resized;
    cv::resize(source, resized, output.size());
    bool has_nonzero_output = false;
    for (int y = 0; y < output.rows; ++y) {
        for (int x = 0; x < output.cols; ++x) {
            const auto original = resized.at<cv::Vec3b>(y, x);
            const auto darkened = output.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; ++c) {
                has_nonzero_output |= darkened[c] > 0;
                if (std::abs(static_cast<int>(darkened[c]) - original[c] * 0.5) > 1.0) {
                    std::cerr << "Output is not half the input at " << x << "," << y << '\n';
                    return 1;
                }
            }
        }
    }
    return has_nonzero_output ? 0 : 1;
}
