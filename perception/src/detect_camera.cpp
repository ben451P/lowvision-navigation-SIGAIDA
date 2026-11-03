// Purpose: run the camera demo using the shared preprocessing and detector code.
// Support raw preview, one-frame detection, and continuous detection with boxes,
// labels, and timing reports. Handle camera capture, window events, and cleanup.
// In detection modes, this program captures a frame, calls preprocessRgbChw()
// from preprocess.cpp, then calls detect() and drawDetections() from detector.cpp.
#include "detector.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <charconv>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

// HighGUI backends expose different properties for detecting a closed window.
bool windowClosed(const char *window) {
#ifdef __linux__
    // GTK has no VISIBLE property; AUTOSIZE is -1 once the window is closed.
    return cv::getWindowProperty(window, cv::WND_PROP_AUTOSIZE) < 0;
#else
    return cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) < 1;
#endif
}

int main(int argc, char *argv[]) {
    constexpr const char *usage =
        "Usage: detect_camera --preview [camera-index]\n"
        "       detect_camera --once <model.onnx> [camera-index] [frame.png]\n"
        "       detect_camera --live <model.onnx> [camera-index] [max-frames]\n"
        "Camera index defaults to 0. Press Esc or Q to quit.\n";
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    // Preview shows raw video; once and live run detection on one or many frames.
    const bool preview = argc >= 2 && std::string_view(argv[1]) == "--preview";
    const bool once = argc >= 2 && std::string_view(argv[1]) == "--once";
    const bool live = argc >= 2 && std::string_view(argv[1]) == "--live";
    if ((!preview || (argc != 2 && argc != 3)) && (!(once || live) || argc < 3 || argc > 5)) {
        std::cerr << usage;
        return 1;
    }
    // A camera index chooses a device; 0 is OpenCV's default camera.
    int cameraIndex = 0;
    if ((preview && argc == 3) || ((once || live) && argc >= 4)) {
        const std::string_view argument(argv[preview ? 2 : 3]);
        // Parse the integer, then check for errors, leftover text, and negative values.
        const auto [end, error] =
            std::from_chars(argument.data(), argument.data() + argument.size(), cameraIndex);
        if (error != std::errc{} || end != argument.data() + argument.size() || cameraIndex < 0) {
            std::cerr << "Invalid camera index: expected a nonnegative integer.\n";
            return 1;
        }
    }
    int maxFrames = 0; // Zero means no limit; an explicit limit must be positive.
    if (live && argc == 5) {
        const std::string_view argument(argv[4]);
        const auto [end, error] =
            std::from_chars(argument.data(), argument.data() + argument.size(), maxFrames);
        if (error != std::errc{} || end != argument.data() + argument.size() || maxFrames <= 0) {
            std::cerr << "Invalid frame limit: expected a positive integer.\n";
            return 1;
        }
    }

    constexpr const char *window = "SIGAIDA camera preview";
    bool windowCreated = false;
    int status = 0;
    try {
        if (once || live) {
            // The environment must outlive the session. Initialize and validate the
            // model before capturing a frame so an incompatible model fails early.
            Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "detect_camera");
            Ort::SessionOptions options;
            const std::filesystem::path modelPath{argv[2]};
            Ort::Session session(environment, modelPath.c_str(), options);
            validateYoloeModel(session);

            // VideoCapture owns the camera and releases it when it leaves scope.
            cv::VideoCapture camera(cameraIndex);
            if (!camera.isOpened())
                throw std::runtime_error("Could not open camera " + std::to_string(cameraIndex));
            if (live) {
                cv::namedWindow(window, cv::WINDOW_NORMAL);
                windowCreated = true;
                std::cout << "Live detection. Press Esc or Q, or close the window to exit.\n";
                std::uint64_t processed = 0;
                double totalInferenceMs = 0;
                double totalCaptureMs = 0, totalPreprocessMs = 0, totalDetectorMs = 0;
                double totalDisplayMs = 0;
                const auto elapsedMs = [](auto start, auto end) {
                    return std::chrono::duration<double, std::milli>(end - start).count();
                };
                // Start after model/camera setup; elapsed loop time includes the first frame.
                const auto loopStart = std::chrono::steady_clock::now();
                const auto report = [&] {
                    const double seconds =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - loopStart)
                            .count();
                    if (processed > 0 && seconds > 0) {
                        std::cout << std::fixed << std::setprecision(2) << "Frames: " << processed
                                  << " | Average ONNX inference: " << totalInferenceMs / processed
                                  << " ms | Loop throughput: " << processed / seconds << " FPS\n";
                        std::cout << "Average ms: capture " << totalCaptureMs / processed
                                  << ", preprocessing " << totalPreprocessMs / processed
                                  << ", detector including decode " << totalDetectorMs / processed
                                  << ", drawing/display/events " << totalDisplayMs / processed
                                  << '\n';
                    }
                };
                while (true) {
                    const auto frameStart = std::chrono::steady_clock::now();
                    cv::Mat frame;
                    if (!camera.read(frame) || frame.empty())
                        throw std::runtime_error(
                            "Camera capture failed or returned an empty frame");
                    const auto captured = std::chrono::steady_clock::now();
                    // A fresh input keeps this frame's pixels and letterbox transform together.
                    auto input = preprocessRgbChw(frame);
                    const auto preprocessed = std::chrono::steady_clock::now();
                    double inferenceMs = 0;
                    const auto detections = detect(session, input, 0.25f, &inferenceMs);
                    const auto detected = std::chrono::steady_clock::now();
                    totalInferenceMs += inferenceMs;
                    drawDetections(frame, detections, yoloeClassNames());
                    cv::imshow(window, frame);
                    ++processed;
                    const int key = cv::waitKey(1);
                    const auto displayed = std::chrono::steady_clock::now();
                    totalCaptureMs += elapsedMs(frameStart, captured);
                    totalPreprocessMs += elapsedMs(captured, preprocessed);
                    totalDetectorMs += elapsedMs(preprocessed, detected);
                    totalDisplayMs += elapsedMs(detected, displayed);
                    if (key == 27 || key == 'q' || key == 'Q' || windowClosed(window) ||
                        (maxFrames > 0 && processed >= static_cast<std::uint64_t>(maxFrames)))
                        break;
                    if (processed % 30 == 0)
                        report();
                }
                report();
                cv::destroyAllWindows();
                windowCreated = false;
                return 0;
            }
            cv::Mat frame;
            if (!camera.read(frame) || frame.empty())
                throw std::runtime_error("Camera capture failed or returned an empty frame");
            // Save before drawing so the optional image contains the original pixels.
            if (argc == 5 && !cv::imwrite(argv[4], frame))
                throw std::runtime_error("Could not save captured frame: " + std::string(argv[4]));
            // Prepare an owning RGB/CHW buffer, then run inference and decode boxes
            // into original-frame coordinates. Keep input alive during detect().
            auto input = preprocessRgbChw(frame);
            const auto detections = detect(session, input);
            std::cout << "Detections: " << detections.size() << '\n';
            for (const auto &d : detections)
                std::cout << "  " << yoloeClassNames()[d.classId] << " (class " << d.classId
                          << ") confidence " << d.confidence << " box [" << d.box.x << ','
                          << d.box.y << ',' << d.box.width << ',' << d.box.height << "]\n";
            // The frame owns its pixels after capture, so the camera can be released
            // before drawing and waiting for the user to close the result window.
            camera.release();
            drawDetections(frame, detections, yoloeClassNames());
            cv::namedWindow(window, cv::WINDOW_NORMAL);
            windowCreated = true;
            cv::imshow(window, frame);
            std::cout << "Press Esc or Q, or close the window to exit.\n";
            // A short waitKey processes window events as well as checking for keys.
            while (true) {
                const int key = cv::waitKey(1);
                if (key == 27 || key == 'q' || key == 'Q' || windowClosed(window))
                    break;
            }
            cv::destroyAllWindows();
            windowCreated = false;
            return 0;
        }
        // The camera releases its device when this scope ends, including on exceptions.
        cv::VideoCapture camera(cameraIndex);
        if (!camera.isOpened())
            throw std::runtime_error("Could not open camera " + std::to_string(cameraIndex));

        cv::namedWindow(window, cv::WINDOW_NORMAL);
        windowCreated = true;
        std::cout << "Previewing camera " << cameraIndex << " using " << camera.getBackendName()
                  << ". Press Esc or Q to quit.\n";
        cv::Mat frame;
        // Preview reads and displays successive frames without running inference.
        while (true) {
            if (!camera.read(frame) || frame.empty())
                throw std::runtime_error("Camera capture failed or returned an empty frame");
            cv::imshow(window, frame);
            // waitKey also processes window events; zero would block until a keypress.
            const int key = cv::waitKey(1);
            if (key == 27 || key == 'q' || key == 'Q')
                break;
            if (windowClosed(window))
                break;
        }
    } catch (const std::exception &error) {
        // Report OpenCV, ONNX Runtime, and other failures to the terminal.
        std::cerr << ((once || live) ? "Camera detection error: " : "Camera preview error: ")
                  << error.what() << '\n';
        status = 1;
    }
    if (windowCreated) {
        try {
            cv::destroyAllWindows();
        } catch (const cv::Exception &error) {
            std::cerr << "Window cleanup error: " << error.what() << '\n';
            status = 1;
        }
    }
    return status;
}
