#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include <charconv>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

int main(int argc, char *argv[]) {
    constexpr const char *usage = "Usage: detect_camera --preview [camera-index]\n"
                                  "Camera index defaults to 0. Press Esc or Q to quit.\n";
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    if ((argc != 2 && argc != 3) || std::string_view(argv[1]) != "--preview") {
        std::cerr << usage;
        return 1;
    }
    int cameraIndex = 0;
    if (argc == 3) {
        const std::string_view argument(argv[2]);
        const auto [end, error] =
            std::from_chars(argument.data(), argument.data() + argument.size(), cameraIndex);
        if (error != std::errc{} || end != argument.data() + argument.size() || cameraIndex < 0) {
            std::cerr << "Invalid camera index: expected a nonnegative integer.\n";
            return 1;
        }
    }

    constexpr const char *window = "SIGAIDA camera preview";
    bool windowCreated = false;
    int status = 0;
    try {
        // The camera releases its device when this scope ends, including on exceptions.
        cv::VideoCapture camera(cameraIndex);
        if (!camera.isOpened())
            throw std::runtime_error("Could not open camera " + std::to_string(cameraIndex));

        cv::namedWindow(window, cv::WINDOW_NORMAL);
        windowCreated = true;
        std::cout << "Previewing camera " << cameraIndex << " using " << camera.getBackendName()
                  << ". Press Esc or Q to quit.\n";
        cv::Mat frame;
        while (true) {
            if (!camera.read(frame) || frame.empty())
                throw std::runtime_error("Camera capture failed or returned an empty frame");
            cv::imshow(window, frame);
            // waitKey also processes window events; zero would block until a keypress.
            const int key = cv::waitKey(1);
            if (key == 27 || key == 'q' || key == 'Q')
                break;
#ifdef __linux__
            // GTK has no VISIBLE property; AUTOSIZE is -1 once the window is closed.
            const bool closed = cv::getWindowProperty(window, cv::WND_PROP_AUTOSIZE) < 0;
#else
            const bool closed = cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) < 1;
#endif
            if (closed)
                break;
        }
    } catch (const std::exception &error) {
        std::cerr << "Camera preview error: " << error.what() << '\n';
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
