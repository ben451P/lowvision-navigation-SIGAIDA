#include <opencv2/imgcodecs.hpp>

#include <array>
#include <cstdlib>
#include <iostream>

int main(int argc, char *argv[]) {
    if (argc != 2)
        return 1;
    const cv::Mat image = cv::imread(argv[1], cv::IMREAD_UNCHANGED);
    if (image.rows != 2 || image.cols != 3 || image.type() != CV_8UC1) {
        std::cerr << "Expected a 3x2 single-channel 8-bit image\n";
        return 1;
    }
    // Independent expected luminances for red, green, blue, white, black, gray.
    constexpr std::array<int, 6> expected{76, 150, 29, 255, 0, 128};
    for (int i = 0; i < 6; ++i) {
        if (std::abs(static_cast<int>(image.at<unsigned char>(i / 3, i % 3)) - expected[i]) > 1) {
            std::cerr << "Unexpected grayscale value at pixel " << i << '\n';
            return 1;
        }
    }
    return 0;
}
