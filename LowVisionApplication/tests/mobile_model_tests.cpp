#include "NavigatorBackend.hpp"
#include "PersonalRecognition.hpp"
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
using namespace navigator;
int main(int argc, char **argv) {
    assert(argc == 2);
    std::string root = argv[1];
    auto path = [&](std::string name) { return root + "/" + name; };
    std::ifstream schemaFile(path("schema.sql"));
    std::string schema((std::istreambuf_iterator<char>(schemaFile)), {});
    Backend backend;
    backend.configure(path("yoloe-26n-seg.onnx"), path("personal_encoder.onnx"), "test-encoder",
                      ":memory:", schema);
    assert(backend.classes().size() == 15 || backend.classes().size() == 23);
    auto result = backend.sample(path("original.png"));
    assert(result.status == Status::found && result.distanceMeters == -1);
    std::cout << result.message << "\n";
    // Exercise the complete live backend with a real image and borrowed padded planes.
    auto portrait = cv::imread(path("original.png"));
    cv::copyMakeBorder(portrait, portrait, 0, portrait.rows % 2, 0, portrait.cols % 2,
                       cv::BORDER_REPLICATE);
    cv::Mat bgra;
    cv::cvtColor(portrait, bgra, cv::COLOR_BGR2BGRA);
    Frame frame;
    frame.sessionID = "real-image";
    frame.timestamp = 1;
    frame.trackingNormal = true;
    const size_t nativeWidth = portrait.rows, nativeHeight = portrait.cols;
    assert(nativeWidth % 2 == 0 && nativeHeight % 2 == 0);
    std::vector<unsigned char> y((nativeWidth + 8) * nativeHeight);
    std::vector<unsigned char> uv((nativeWidth + 8) * nativeHeight / 2);
    frame.y = {y.data(), nativeWidth, nativeHeight, nativeWidth + 8};
    frame.cbcr = {uv.data(), nativeWidth / 2, nativeHeight / 2, nativeWidth + 8};
    frame.bgra = {bgra.data, size_t(bgra.cols), size_t(bgra.rows), bgra.step};
    frame.intrinsics = {500, 0, 0, 0, 500, 0, float(nativeWidth / 2), float(nativeHeight / 2), 1};
    frame.cameraToWorld = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    result = backend.process(frame, "person");
    assert(result.status == Status::found && result.distanceMeters == -1);
    ++frame.timestamp;
    result = backend.process(frame, "person", "sample person");
    assert(result.status == Status::readyToEnroll);
    assert(backend.savedItems().empty());
    // A detector miss must leave enrollment pending, not create a broken item or consume it.
    cv::Mat blank = cv::Mat::zeros(bgra.size(), bgra.type());
    frame.bgra.data = blank.data;
    ++frame.timestamp;
    result = backend.process(frame, "person", "sample person", 1);
    assert(result.status == Status::enrollmentPending);
    assert(backend.savedItems().empty());
    frame.bgra.data = bgra.data;
    ++frame.timestamp;
    result = backend.process(frame, "person", "sample person", 1);
    assert(result.status == Status::enrolled);
    assert(result.message.find("Saved a view") != std::string::npos);
    assert(backend.savedItems().size() == 1 && backend.savedItems()[0].views == 1);
    ++frame.timestamp;
    result = backend.process(frame, "person", "sample person", 1);
    assert(result.status == Status::enrolled && backend.savedItems()[0].views == 2);
    ++frame.timestamp;
    result = backend.process(frame, "person", "sample person");
    assert(result.status == Status::found);
    frame.trackingNormal = false;
    frame.allowImageOnly = true;
    ++frame.timestamp;
    result = backend.process(frame, "person", "sample person");
    assert(result.status == Status::found && result.distanceMeters == -1);
    assert(result.targetWorld.empty() && result.doorWorld.empty());
    frame.trackingNormal = true;
    frame.allowImageOnly = false;
    ++frame.timestamp;
    result = backend.process(frame, "person", "sample person", 2);
    assert(result.message.find("Saved a lookalike") != std::string::npos);
    ++frame.timestamp;
    result = backend.process(frame, "person", "sample person");
    assert(result.status == Status::searching);
    backend.clearMemory(false);
    assert(backend.savedItems().size() == 1); // Spatial clear preserves enrollment.
    backend.clearMemory(true);
    assert(backend.savedItems().empty());
    auto malformed = frame;
    malformed.bgra.bytesPerRow = 1;
    assert(backend.process(malformed, "person").status == Status::invalidFrame);
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "mobile-test");
    const auto db =
        (std::filesystem::temp_directory_path() / "sigaida-mobile-model-test.db").string();
    std::filesystem::remove(db);
    auto image = cv::imread(path("encoder_fixture.png"));
    std::vector<float> vector;
    {
        PersonalRecognition personal(env, path("personal_encoder.onnx"), "test-encoder", db);
        vector = personal.embed(image);
        std::ifstream fixture(path("encoder_fixture.txt"));
        float expected, dot = 0, norm = 0;
        size_t i = 0;
        while (fixture >> expected) {
            assert(i < vector.size());
            dot += expected * vector[i++];
            norm += expected * expected;
        }
        assert(i == vector.size());
        float cosine = dot / std::sqrt(norm);
        std::cout << "Native preprocessing + encoder cosine vs Python: " << cosine << "\n";
        assert(cosine > .999f);
        personal.enroll("my bag", "backpack", vector);
        personal.enroll("my bottle", "bottle", vector);
        auto items = personal.items();
        assert(items.size() == 2 && items[0].name == "my bag" && items[1].name == "my bottle");
        assert(items[0].views == 1 && items[0].negatives == 0);
        assert(personal.category("my bag") == "backpack");
        assert(personal.score("my bag", vector) > .99f);
        bool refused = false;
        try {
            personal.enroll("my bag", "chair", vector);
        } catch (...) {
            refused = true;
        }
        assert(refused);
    }
    {
        PersonalRecognition personal(env, path("personal_encoder.onnx"), "test-encoder", db);
        assert(personal.score("my bag", vector) > .99f); // Persists through restart.
        personal.enroll("my bag", "backpack", vector, true);
        const auto items = personal.items();
        assert(items.size() == 2 && items[0].views == 1 && items[0].negatives == 1);
        assert(personal.score("my bag", vector) == -1); // Tied lookalike rejects.
    }
    {
        PersonalRecognition changed(env, path("personal_encoder.onnx"), "different-model", db);
        assert(changed.items().size() == 2 && changed.items()[0].views == 0);
        bool refused = false;
        try {
            changed.score("my bag", vector);
        } catch (...) {
            refused = true;
        }
        assert(refused);
    }
    {
        PersonalRecognition personal(env, path("personal_encoder.onnx"), "test-encoder", db);
        personal.clear();
        assert(personal.items().empty());
    }
    {
        PersonalRecognition personal(env, path("personal_encoder.onnx"), "test-encoder", db);
        assert(personal.items().empty()); // Clearing persists across restart.
        personal.enroll("new item", "person", vector);
        assert(personal.items().size() == 1);
    }
    std::filesystem::remove(db);
    std::cout << "Real detector, real encoder, enrollment persistence, negative rejection and "
                 "model separation passed.\n";
}
