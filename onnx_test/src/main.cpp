#include <onnxruntime_cxx_api.h>

#include <iostream>

int main() {
    Ort::Env env(
        ORT_LOGGING_LEVEL_WARNING,
        "onnx_test"
    );

    std::cout << "ONNX Rutnime initialized successfully!\n";

    return 0;
}