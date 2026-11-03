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

void unitTests() {
    // Odd padding: 319 rows -> 159 above, 160 below. Also catches RGB/CHW errors.
    cv::Mat image(321, 640, CV_8UC3, cv::Scalar(10, 20, 30));
    auto input = preprocessRgbChw(image);
    require(input.left == 0 && input.top == 159 && input.scale == 1, "Odd padding mismatch");
    require(std::abs(input.pixels[0] - 114.0f / 255) < 1e-6f, "Missing padding");
    require(std::abs(input.pixels[159 * 640] - 30.0f / 255) < 1e-6f, "RGB red mismatch");
    require(std::abs(input.pixels[640 * 640 + 159 * 640] - 20.0f / 255) < 1e-6f,
            "CHW green mismatch");
    require(std::abs(input.pixels[2 * 640 * 640 + 159 * 640] - 10.0f / 255) < 1e-6f,
            "CHW blue mismatch");
    require(std::abs(input.pixels[480 * 640] - 114.0f / 255) < 1e-6f, "Bottom padding mismatch");
    auto portrait = preprocessRgbChw(cv::Mat(640, 321, CV_8UC3, cv::Scalar(0, 0, 0)));
    require(portrait.left == 159 && portrait.top == 0, "Portrait padding mismatch");
    auto tie = preprocessRgbChw(cv::Mat(1280, 641, CV_8UC3, cv::Scalar(0, 0, 0)));
    require(tie.left == 160, "Resize must use Python ties-to-even rounding");
    auto thin = preprocessRgbChw(cv::Mat(2000, 1, CV_8UC3, cv::Scalar(0, 0, 0)));
    require(thin.left == 319, "Thin image must retain at least one pixel");
    rejects([] { preprocessRgbChw(cv::Mat()); }, "Empty image accepted");
    rejects([] { preprocessRgbChw(cv::Mat(1, 1, CV_8UC1)); }, "Grayscale image accepted");

    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> rows(300 * 38), masks(32 * 160 * 160);
    std::vector<int64_t> rowShape{1, 300, 38}, maskShape{1, 32, 160, 160};
    auto predictions = Ort::Value::CreateTensor<float>(memory, rows.data(), rows.size(),
                                                       rowShape.data(), rowShape.size());
    auto prototypes = Ort::Value::CreateTensor<float>(memory, masks.data(), masks.size(),
                                                      maskShape.data(), maskShape.size());
    const auto decode = [&] { return decodeYoloeDetections(predictions, prototypes, input); };
    require(decode().empty(), "Zero scores must produce no detections");
    // Same box, different classes: both must survive, since this export is NMS-free.
    for (int i = 0; i < 2; ++i) {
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
    require(detections[0].box == cv::Rect2f(10, 20, 100, 80), "xyxy/padding reversal mismatch");
    require(detections[1].classId == 1, "Class field misread as a class score");
    rows[4] = 0.25f;
    require(decode().size() == 1, "Confidence threshold must be strict, matching Python");
    rows[4] = 0.9f;
    rows[0] = -100;
    rows[1] = -100;
    rows[2] = 1000;
    rows[3] = 1000;
    require(decode()[0].box == cv::Rect2f(0, 0, 640, 321), "Box clipping mismatch");
    rows[2] = -200;
    require(decode().size() == 1, "Degenerate clipped box retained");
    rows[2] = 1000;
    rows[5] = 15;
    rejects(decode, "Out-of-vocabulary class accepted");
    rows[5] = 1.5f;
    rejects(decode, "Fractional class accepted");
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
    auto scaled = preprocessRgbChw(cv::Mat(642, 1280, CV_8UC3, cv::Scalar(0, 0, 0)));
    rows[0] = 10;
    rows[1] = 179;
    rows[2] = 110;
    rows[3] = 259;
    require(decodeYoloeDetections(predictions, prototypes, scaled)[0].box ==
                cv::Rect2f(20, 40, 200, 160),
            "Scale reversal mismatch");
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
