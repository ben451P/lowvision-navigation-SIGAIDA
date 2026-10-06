#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <iostream>

int main(int argc, char *argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: opencv_demo <input-image> <output-image>\n";
        return 1;
    }
    try {
        const cv::Mat input = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (input.empty()) {
            std::cerr << "Could not load image: " << argv[1] << '\n';
            return 1;
        }
        cv::Mat grayscale;
        cv::cvtColor(input, grayscale, cv::COLOR_BGR2GRAY);
        if (!cv::imwrite(argv[2], grayscale)) {
            std::cerr << "Could not save image: " << argv[2] << '\n';
            return 1;
        }
        std::cout << "Saved " << grayscale.cols << "x" << grayscale.rows << " grayscale image to "
                  << argv[2] << '\n';
    } catch (const cv::Exception &error) {
        std::cerr << "OpenCV error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
