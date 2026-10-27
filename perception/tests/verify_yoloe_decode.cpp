#include "yoloe_detector.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <typename Function> void requireFailure(Function fn) {
    bool failed = false;
    try {
        fn();
    } catch (const std::exception &) {
        failed = true;
    }
    require(failed, "Invalid input was accepted");
}
} // namespace

int main(int argc, char *argv[]) {
    try {
        // Optional integration-test fixture: expose the exact native input tensor.
        if (argc == 4) {
            const int size = std::stoi(argv[3]);
            require(size >= 32 && size <= 2048 && size % 32 == 0, "Invalid fixture size");
            const auto input = preprocessYoloe(cv::imread(argv[1]), {size, size});
            std::ofstream output(argv[2], std::ios::binary);
            output.write(reinterpret_cast<const char *>(input.tensor.data()),
                         input.tensor.size() * sizeof(float));
            output.close();
            require(static_cast<bool>(output), "Cannot save preprocessing fixture");
            return 0;
        }
        require(argc == 1, "Expected no arguments, or image, tensor-output and size");
        const YoloeContract contract{{64, 64}, {"chair", "towel"}, 32, "images", "output0"};
        const cv::Mat image(100, 200, CV_8UC3, cv::Scalar(10, 20, 30));
        const auto input = preprocessYoloe(image, contract.inputSize);
        require(input.left == 0 && input.top == 16 && input.resizedSize == cv::Size(64, 32),
                "Letterbox geometry incorrect");
        require(std::abs(input.tensor[0] - 114.0f / 255) < 1e-6, "Padding value incorrect");
        require(std::abs(input.tensor[32 * 64 + 32] - 30.0f / 255) < 1e-6,
                "BGR-to-RGB/normalization incorrect");
        const auto portrait = preprocessYoloe(cv::Mat::zeros(201, 51, CV_8UC3), {64, 64});
        require(portrait.resizedSize == cv::Size(16, 64) && portrait.left == 24,
                "Portrait letterbox incorrect");
        const auto odd = preprocessYoloe(cv::Mat::zeros(101, 201, CV_8UC3), {64, 64});
        require(odd.resizedSize == cv::Size(64, 32), "Odd-size resize incorrect");

        constexpr size_t count = 3;
        std::vector<float> values(38 * count, 0);
        for (size_t i = 0; i < count; ++i) {
            values[i] = 32;
            values[count + i] = 32;
            values[2 * count + i] = 32;
            values[3 * count + i] = 16;
            // Mask coefficients may be large: they must not become classes.
            values[6 * count + i] = 100;
        }
        values[4 * count] = 0.9f;
        values[4 * count + 1] = 0.8f;
        values[5 * count + 2] = 0.7f;
        const std::vector<int64_t> shape{1, 38, 3};
        const auto boxes = decodeYoloe(values, shape, contract, input);
        require(boxes.size() == 2, "NMS must remove same-class duplicate but retain other class");
        require(boxes[0].classId == 0 && boxes[1].classId == 1, "Wrong class IDs");
        require(std::abs(boxes[0].box.x - 50) <= 1 && std::abs(boxes[0].box.y - 25) <= 1 &&
                    std::abs(boxes[0].box.width - 100) <= 2 &&
                    std::abs(boxes[0].box.height - 50) <= 2,
                "Box coordinates not restored to original image");
        require(decodeYoloe(values, shape, contract, input, 0.95f).empty(),
                "No-detection path failed");
        requireFailure([&] { decodeYoloe(values, {1, 7, 3}, contract, input); });
        requireFailure([&] { decodeYoloe(std::span(values).first(2), shape, contract, input); });
        requireFailure([&] { decodeYoloe(values, shape, contract, input, 0); });
        requireFailure([&] {
            decodeYoloe(values, shape, contract, input, std::numeric_limits<float>::quiet_NaN());
        });
        values[0] = std::numeric_limits<float>::quiet_NaN();
        values[2 * count + 1] = -1;
        values[5 * count + 2] = std::numeric_limits<float>::infinity();
        require(decodeYoloe(values, shape, contract, input).empty(),
                "Nonfinite/invalid predictions were not discarded");
        const YoloeContract endToEnd{
            {64, 64},  {"person", "chair", "table", "door", "towel", "backpack"},
            32,        "images",
            "output0", true};
        std::vector<float> rows(300 * 38, 0);
        for (int r = 0; r < 3; ++r) {
            rows[r * 38] = 16;
            rows[r * 38 + 1] = 24;
            rows[r * 38 + 2] = 48;
            rows[r * 38 + 3] = 40;
            rows[r * 38 + 4] = 0.9f;
            rows[r * 38 + 5] = r == 2 ? 4 : 0;
            rows[r * 38 + 6] = std::numeric_limits<float>::quiet_NaN();
        }
        const auto e2eBoxes = decodeYoloeEndToEnd(rows, {1, 300, 38}, endToEnd, input);
        require(e2eBoxes.size() == 3, "NMS-free rows must not get duplicate suppression");
        require(e2eBoxes[2].classId == 4, "NMS-free towel class ID incorrect");
        require(e2eBoxes[0].box == cv::Rect(50, 25, 100, 50),
                "NMS-free xyxy coordinates misread as center/size");
        require(decodeYoloeEndToEnd(rows, {1, 300, 38}, endToEnd, input, 0.95f).empty(),
                "NMS-free confidence filter failed");
        requireFailure([&] { decodeYoloeEndToEnd(rows, {1, 38, 300}, endToEnd, input); });
        requireFailure(
            [&] { decodeYoloeEndToEnd(std::span(rows).first(6), {1, 300, 38}, endToEnd, input); });
        rows[5] = 6;         // Out-of-range class.
        rows[38 + 5] = 1.5f; // Fractional class ID must not be truncated.
        rows[2 * 38 + 4] = std::numeric_limits<float>::infinity();
        require(decodeYoloeEndToEnd(rows, {1, 300, 38}, endToEnd, input).empty(),
                "NMS-free malformed rows were accepted");
        std::cout
            << "YOLOE geometry, mask-channel separation, NMS and invalid-input checks passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
