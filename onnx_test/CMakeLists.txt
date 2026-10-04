set(ONNXRUNTIME_ROOT "C:/dev/onnxruntime-win-x64-1.30.0")

cmake_minimum_required(VERSION 3.20)

project(onnx_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(
    onnx_test
    src/main.cpp
)

target_include_directories(
    onnx_test
    PRIVATE
    "${ONNXRUNTIME_ROOT}/include"
)

target_link_libraries(
    onnx_test
    PRIVATE
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
)