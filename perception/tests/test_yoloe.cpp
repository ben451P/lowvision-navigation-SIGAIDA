// Purpose: test preprocessing and detection decoding with model-independent inputs.
// When given a model, image, and Python reference files, also check repeated
// inference, timing, and C++/Python agreement using one ONNX Runtime session.
#include "detector.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class Action> void rejects(Action action, const char *message) {
    bool rejected = false;
    try {
        action();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, message);
}

// Check how the image is prepared, then give the decoder fake model predictions to check
// confidence filtering, box coordinates, class IDs, and invalid inputs.
void unitTests() {
    // Odd padding: 319 rows -> 159 above, 160 below. Also catches RGB/CHW errors.
    cv::Mat image(321, 640, CV_8UC3, cv::Scalar(10, 20, 30));
    auto input = preprocessRgbChw(image);

    // Check whether the preprocess result is correct.
    require(input.left == 0 && input.top == 159 && input.scale == 1, "Odd padding mismatch");
    require(input.resizedSize == cv::Size(640, 321), "Landscape content dimensions mismatch");
    require(std::abs(input.pixels[0] - 114.0f / 255) < 1e-6f, "Missing padding");
    require(std::abs(input.pixels[159 * 640] - 30.0f / 255) < 1e-6f, "RGB red mismatch");
    require(std::abs(input.pixels[640 * 640 + 159 * 640] - 20.0f / 255) < 1e-6f,
            "CHW green mismatch");
    require(std::abs(input.pixels[2 * 640 * 640 + 159 * 640] - 10.0f / 255) < 1e-6f,
            "CHW blue mismatch");
    require(std::abs(input.pixels[480 * 640] - 114.0f / 255) < 1e-6f, "Bottom padding mismatch");

    // Check Edge Cases
    auto portrait = preprocessRgbChw(cv::Mat(640, 321, CV_8UC3, cv::Scalar(0, 0, 0)));
    require(portrait.left == 159 && portrait.top == 0, "Portrait padding mismatch");
    require(portrait.resizedSize == cv::Size(321, 640), "Portrait content dimensions mismatch");
    auto tie = preprocessRgbChw(cv::Mat(1280, 641, CV_8UC3, cv::Scalar(0, 0, 0)));
    require(tie.left == 160, "Resize must use Python ties-to-even rounding");
    require(tie.resizedSize == cv::Size(320, 640), "Rounded content dimensions mismatch");
    auto thin = preprocessRgbChw(cv::Mat(2000, 1, CV_8UC3, cv::Scalar(0, 0, 0)));
    require(thin.left == 319, "Thin image must retain at least one pixel");
    require(thin.resizedSize == cv::Size(1, 640), "Thin image content dimensions mismatch");

    // Check invalid inputs
    rejects([] { preprocessRgbChw(cv::Mat()); }, "Empty image accepted");
    rejects([] { preprocessRgbChw(cv::Mat(1, 1, CV_8UC1)); }, "Grayscale image accepted");

    // Check whether the postprocess result is correct.
    // Build fake model outputs by hand. MemoryInfo describes the CPU storage, and the two
    // vectors allocate it and initialize all values to zero.
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> rows(300 * 38), masks(32 * 160 * 160);
    // Each prediction row holds four box coordinates, a confidence, a class ID, and 32 mask
    // weights. The other output holds the 32 shared 160x160 maps used to build instance masks.
    std::vector<int64_t> rowShape{1, 300, 38}, maskShape{1, 32, 160, 160};
    // These tensors wrap the vectors, so edits to rows or masks affect the next decode() call.
    auto predictions = Ort::Value::CreateTensor<float>(memory, rows.data(), rows.size(),
                                                       rowShape.data(), rowShape.size());
    auto prototypes = Ort::Value::CreateTensor<float>(memory, masks.data(), masks.size(),
                                                      maskShape.data(), maskShape.size());
    const auto decode = [&] { return decodeYoloeDetections(predictions, prototypes, input); };
    require(decode().empty(), "Zero scores must produce no detections");

    // Give two predictions the same box and different class IDs. Both should be kept.
    // The decoder applies no extra overlap filtering to this model's predictions.
    for (int i = 0; i < 2; ++i) {
        // Jump to the start of prediction i. The box uses x1, y1, x2, y2 in padded coordinates.
        float *row = rows.data() + i * 38;
        row[0] = 10;
        row[1] = 179;
        row[2] = 110;
        row[3] = 259;
        row[4] = 0.9f - i * 0.1f;
        row[5] = static_cast<float>(i);
    }
    auto detections = decode();
    require(detections.size() == 2, "Additional NMS incorrectly suppressed overlapping detections");
    // Subtract the 159 rows of top padding, then express the box as x, y, width, height.
    require(detections[0].box == cv::Rect2f(10, 20, 100, 80), "xyxy/padding reversal mismatch");
    require(detections[1].classId == 1, "Class field misread as a class score");

    // A prediction must score above 0.25 to be kept. The first score is exactly 0.25,
    // so only the second prediction should remain.
    rows[4] = 0.25f;
    require(decode().size() == 1, "Confidence threshold must be strict, matching Python");

    // Restore the first score and give it a box larger than the image. The decoder should
    // clip it to the image bounds. Moving its right edge left of the image drops that box.
    rows[4] = 0.9f;
    rows[0] = -100;
    rows[1] = -100;
    rows[2] = 1000;
    rows[3] = 1000;
    require(decode()[0].box == cv::Rect2f(0, 0, 640, 321), "Box clipping mismatch");
    rows[2] = -200;
    require(decode().size() == 1, "Degenerate clipped box retained");

    // Restore the right edge and check the 23-class boundary. Valid IDs run from 0 to 22.
    rows[2] = 1000;
    rows[5] = 22;
    require(decode()[0].classId == 22, "Last supported class was not decoded");
    rows[5] = 23;
    rejects(decode, "Out-of-vocabulary class accepted");
    rows[5] = 1.5f;
    rejects(decode, "Fractional class accepted");

    // Restore each field after testing an invalid value so the next check isolates its cause.
    rows[5] = 0;
    rows[4] = 1.1f;
    rejects(decode, "Invalid confidence accepted");
    rows[4] = 0.9f;
    rows[37] = std::numeric_limits<float>::quiet_NaN();
    rejects(decode, "Non-finite prediction accepted");
    rows[37] = 0;
    masks[0] = std::numeric_limits<float>::infinity();
    rejects(decode, "Non-finite prototype accepted");
    masks[0] = 0;

    // Swap the row and field dimensions. The float count still matches, but the shape is wrong.
    std::vector<int64_t> badShape{1, 38, 300};
    auto bad = Ort::Value::CreateTensor<float>(memory, rows.data(), rows.size(), badShape.data(),
                                               badShape.size());
    rejects([&] { decodeYoloeDetections(bad, prototypes, input); }, "Wrong layout accepted");
    rejects([&] { decodeYoloeDetections(predictions, bad, input); },
            "Wrong prototype shape accepted");
    rejects([&] { decodeYoloeDetections(predictions, prototypes, input, -1); },
            "Invalid threshold accepted");
    input.pixels.clear();
    rejects(decode, "Wrong input buffer size accepted");

    // Test the same padded box with an image resized by 0.5. Undoing that scale doubles
    // the original example's coordinates and dimensions after subtracting the padding.
    auto scaled = preprocessRgbChw(cv::Mat(642, 1280, CV_8UC3, cv::Scalar(0, 0, 0)));
    rows[0] = 10;
    rows[1] = 179;
    rows[2] = 110;
    rows[3] = 259;
    require(decodeYoloeDetections(predictions, prototypes, scaled)[0].box ==
                cv::Rect2f(20, 40, 200, 160),
            "Scale reversal mismatch");

    // Invalid content dimensions must be rejected before a future mask crop uses them.
    for (const cv::Size size :
         {cv::Size(0, 321), cv::Size(640, 0), cv::Size(-1, 321), cv::Size(641, 321),
          cv::Size(640, std::numeric_limits<int>::max())}) {
        auto invalid = scaled;
        invalid.resizedSize = size;
        rejects([&] { decodeYoloeDetections(predictions, prototypes, invalid); },
                "Invalid content dimensions accepted");
    }
    auto invalid = scaled;
    --invalid.top; // The rectangle fits but is no longer centered.
    rejects([&] { decodeYoloeDetections(predictions, prototypes, invalid); },
            "Off-center vertical content accepted");
    invalid = portrait;
    --invalid.left;
    rejects([&] { decodeYoloeDetections(predictions, prototypes, invalid); },
            "Off-center horizontal content accepted");
}

// Run the real decoder on made-up predictions and mask prototypes for maskTests().
// The blank image supplies the resize and padding information for the chosen original size.
std::vector<Detection> decodeMaskFixture(std::vector<float> &rows, std::vector<float> &planes,
                                         cv::Size size = {640, 640}) {
    auto input = preprocessRgbChw(cv::Mat(size, CV_8UC3, cv::Scalar(0, 0, 0)));
    // Wrap the test buffers in the same tensor shapes as the model's two outputs.
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const int64_t rowShape[]{1, 300, 38}, planeShape[]{1, 32, 160, 160};
    auto predictions =
        Ort::Value::CreateTensor<float>(memory, rows.data(), rows.size(), rowShape, 3);
    auto prototypes =
        Ort::Value::CreateTensor<float>(memory, planes.data(), planes.size(), planeShape, 4);
    return decodeYoloeDetections(predictions, prototypes, input);
}

// Check whether the postprocess reconstructs the correct masks from a known model output.
// Give the decoder fake mask data and check which pixels it marks as part of each object
// in the original image.
void maskTests() {
    // Start with one confident detection covering the image. The mask data starts at zero,
    // so the decoder should keep the detection and return an all-background mask.
    std::vector<float> rows(300 * 38), planes(32 * 160 * 160);
    rows[2] = rows[3] = 640;
    rows[4] = 0.9f;
    auto actual = decodeMaskFixture(rows, planes);
    require(actual.size() == 1, "Empty mask must not remove a confident detection");
    require(actual[0].mask.type() == CV_8UC1 && actual[0].mask.size() == cv::Size(640, 640),
            "Mask must be original-size uint8");
    require(cv::countNonZero(actual[0].mask) == 0, "Zero logits must be background");

    // All channels contribute to a weighted sum, not independent binary masks.
    // Fill the first and last prototype maps with ones. Fields 6 and 37 hold their weights.
    // With weights 2 and -1, every pixel scores +1 and becomes foreground (255).
    std::fill(planes.begin(), planes.begin() + 160 * 160, 1.0f);
    std::fill(planes.begin() + 31 * 160 * 160, planes.end(), 1.0f);
    rows[6] = 2;
    rows[37] = -1;
    actual = decodeMaskFixture(rows, planes);
    require(cv::countNonZero(actual[0].mask == 255) == 640 * 640,
            "Positive weighted sum must be foreground 255");
    // With weights 1 and -2, every pixel scores -1 and becomes background (0).
    rows[6] = 1;
    rows[37] = -2;
    require(cv::countNonZero(decodeMaskFixture(rows, planes)[0].mask) == 0,
            "Negative weighted sum must be background");

    // Use only the last prototype. Its values change sign between columns 79 and 80
    // of the 160-wide map, creating a boundary between the left and right halves.
    rows[6] = 0;
    rows[37] = 1;
    for (int y = 0; y < 160; ++y)
        for (int x = 0; x < 160; ++x)
            planes[31 * 160 * 160 + y * 160 + x] = x - 79.5f;
    std::copy_n(rows.begin(), 38, rows.begin() + 38);
    rows[38 + 37] = -1; // Same class and box, opposite halves selected.
    actual = decodeMaskFixture(rows, planes);
    require(actual.size() == 2 && actual[0].classId == actual[1].classId,
            "Same-class overlapping instances must remain separate");
    // The boundary should land between columns 319 and 320 in the original-size masks.
    require(actual[0].mask.at<uchar>(100, 319) == 0 && actual[0].mask.at<uchar>(100, 320) == 255 &&
                actual[1].mask.at<uchar>(100, 319) == 255 &&
                actual[1].mask.at<uchar>(100, 320) == 0,
            "Prototype coefficients or interpolation boundary misread");
    // Set the second detection's confidence to zero for the remaining single-box cases.
    rows[38 + 4] = 0;

    // Cropping uses integer pixel positions against the float xyxy box.
    // Start with a positive score everywhere. Only columns 11 through 13 and rows 21
    // through 24 should stay foreground for these fractional box edges.
    std::fill(planes.begin(), planes.end(), 1.0f);
    rows[0] = 10.2f;
    rows[1] = 20.2f;
    rows[2] = 13.8f;
    rows[3] = 24.8f;
    cv::Mat expected = cv::Mat::zeros(640, 640, CV_8UC1);
    expected(cv::Rect(11, 21, 3, 4)).setTo(255);
    require(cv::countNonZero(decodeMaskFixture(rows, planes)[0].mask != expected) == 0,
            "Fractional box crop must be half-open");
    // The tightened x-range [10.2, 10.8) contains no integer column.
    rows[2] = 10.8f;
    require(cv::countNonZero(decodeMaskFixture(rows, planes)[0].mask) == 0,
            "Subpixel box may have no foreground pixels");
    // An oversized box should cover the image after clipping to its edges.
    rows[0] = rows[1] = -50;
    rows[2] = rows[3] = 700;
    require(cv::countNonZero(decodeMaskFixture(rows, planes)[0].mask) == 640 * 640,
            "Mask box must clip to image edges");

    // Check unpadding for f=1, f=2, f=4, resized ties, and one-pixel content.
    // The decoder can enlarge the prototype grid so the padding can be cropped on whole
    // pixels. After undoing the letterbox, check the size and both sides of the mask boundary.
    for (const cv::Size size : {cv::Size(640, 321), cv::Size(321, 640), cv::Size(640, 324),
                                cv::Size(641, 1280), cv::Size(1, 2000)}) {
        const bool horizontal = size.width > 1 && size.width < size.height;
        for (int y = 0; y < 160; ++y)
            for (int x = 0; x < 160; ++x)
                planes[31 * 160 * 160 + y * 160 + x] = (horizontal ? x : y) - 79.5f;
        const auto mask = decodeMaskFixture(rows, planes, size)[0].mask;
        const int cx = size.width / 2, cy = size.height / 2;
        require(mask.size() == size &&
                    mask.at<uchar>(horizontal ? cy : cy - 2, horizontal ? cx - 2 : cx) == 0 &&
                    mask.at<uchar>(horizontal ? cy : cy + 2, horizontal ? cx + 2 : cx) == 255,
                "Letterbox reversal shifted mask boundary");
    }

    // A returned mask must own storage after tensor backing buffers leave scope.
    const auto saved = [] {
        std::vector<float> localRows(300 * 38), localPlanes(32 * 160 * 160, 1);
        localRows[2] = localRows[3] = 640;
        localRows[4] = 0.9f;
        localRows[6] = 1;
        return decodeMaskFixture(localRows, localPlanes);
    }();
    // Decode an all-background mask next. The saved mask must still be all foreground.
    std::fill(planes.begin(), planes.end(), 0.0f);
    actual = decodeMaskFixture(rows, planes);
    require(cv::countNonZero(actual[0].mask) == 0 && cv::countNonZero(saved[0].mask) == 640 * 640,
            "Returned masks must survive tensor destruction and later decoding");

    // The largest finite float times a weight of 2 overflows. The decoder should reject it.
    std::fill(planes.begin(), planes.end(), std::numeric_limits<float>::max());
    rows[37] = 2;
    rejects([&] { decodeMaskFixture(rows, planes); }, "Non-finite reconstructed logits accepted");
}

std::vector<float> readFloats(const char *path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(stream), "Cannot read Python reference file");
    const auto bytes = stream.tellg();
    require(bytes >= 0 && bytes % sizeof(float) == 0, "Invalid reference length");
    std::vector<float> values(static_cast<size_t>(bytes) / sizeof(float));
    stream.seekg(0);
    if (!values.empty()) {
        stream.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(bytes));
        require(static_cast<bool>(stream), "Incomplete reference data");
    }
    return values;
}

void integrationTest(char **argv) {
    const auto image = cv::imread(argv[2]);
    auto input = preprocessRgbChw(image);
    const auto expectedInput = readFloats(argv[3]);
    require(expectedInput.size() == input.pixels.size(), "Tensor size differs from Python");
    float maxError = 0;
    for (size_t i = 0; i < expectedInput.size(); ++i)
        maxError = std::max(maxError, std::abs(expectedInput[i] - input.pixels[i]));
    require(maxError < 1e-7f, "C++ letterboxed tensor differs from Python");
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "test_yoloe");
    Ort::SessionOptions options;
    const std::filesystem::path path(argv[1]);
    Ort::Session session(env, path.c_str(), options);
    validateYoloeModel(session);
    const auto expected = readFloats(argv[4]);
    // Exercise repeated inference with fresh input buffers and the same model session.
    for (int iteration = 0; iteration < 3; ++iteration) {
        auto frameInput = preprocessRgbChw(image);
        double inferenceMs = -1;
        const auto actual = detect(session, frameInput, 0.25f, &inferenceMs);
        require(std::isfinite(inferenceMs) && inferenceMs >= 0, "Invalid inference timing");
        require(expected.size() == actual.size() * 6, "Detection count differs from Python");
        for (size_t i = 0; i < actual.size(); ++i) {
            const auto &d = actual[i];
            const float *row = expected.data() + i * 6;
            require(d.classId == static_cast<int>(row[5]), "Detection class differs from Python");
            require(std::abs(d.confidence - row[4]) < 2e-4f, "Confidence differs from Python");
            const float box[]{d.box.x, d.box.y, d.box.width, d.box.height};
            for (int j = 0; j < 4; ++j)
                require(std::abs(box[j] - row[j]) < 0.2f, "Box differs from Python by >0.2 pixels");
        }
    }
    std::cout << "C++/Python parity passed: " << expected.size() / 6
              << " detections; max tensor error " << maxError << '\n';
}

int main(int argc, char **argv) {
    try {
        if (argc == 1) {
            unitTests();
            maskTests();
            std::cout << "YOLOE preprocessing and decoding tests passed\n";
        } else {
            require(argc == 5, "Expected model, image, reference tensor, reference detections");
            integrationTest(argv);
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
