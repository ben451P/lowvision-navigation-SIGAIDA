// Persistent local inference worker: image path in, JSON detections out.
#include "detector.hpp"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <iostream>
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "navigator");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(2);
        const std::filesystem::path path(argv[1]);
        Ort::Session session(env, path.c_str(), options);
        validateYoloeModel(session);
        std::cout << "{\"ready\":true,\"classes\":[";
        for (size_t i = 0; i < yoloeClassNames().size(); ++i) {
            if (i) std::cout << ',';
            std::cout << '\"' << yoloeClassNames()[i] << '\"';
        }
        std::cout << "]}" << std::endl;
        std::string filename;
        while (std::getline(std::cin, filename)) {
            try {
                auto image = cv::imread(filename);
                if (image.empty()) throw std::runtime_error("Invalid image");
                auto prepared = preprocessRgbChw(image);
                auto detections = detect(session, prepared);
                std::cout << "{\"image_w\":" << image.cols << ",\"image_h\":"
                          << image.rows << ",\"detections\":[";
                for (size_t i = 0; i < detections.size(); ++i) {
                    const auto &d = detections[i];
                    if (i) std::cout << ',';
                    std::cout << "{\"class\":\"" << yoloeClassNames()[d.classId]
                              << "\",\"conf\":" << d.confidence << ",\"bbox\":["
                              << d.box.x << ',' << d.box.y << ',' << d.box.x + d.box.width
                              << ',' << d.box.y + d.box.height << "]}";
                }
                std::cout << "]}" << std::endl;
            } catch (const std::exception &e) {
                std::cerr << e.what() << '\n';
                std::cout << "{\"error\":\"Image inference failed\"}" << std::endl;
            }
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
