cmake_minimum_required(VERSION 3.20)
project(perception LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(onnxruntime CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES onnxruntime REQUIRED)

add_library(perception_core src/preprocess.cpp src/detector.cpp src/yoloe_detector.cpp)
target_include_directories(perception_core PUBLIC src ${OpenCV_INCLUDE_DIRS} ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(perception_core PUBLIC ${OpenCV_LIBS} onnxruntime::onnxruntime nlohmann_json::nlohmann_json)

add_executable(detect_image src/detect_image.cpp)
target_link_libraries(detect_image PRIVATE perception_core)

# Integration demo: grayscale OpenCV path or image-to-image ONNX smoke model.
add_executable(opencv_demo examples/opencv_demo.cpp)
target_link_libraries(opencv_demo PRIVATE perception_core)

include(CTest)
if(BUILD_TESTING)
    add_executable(verify_yoloe_decode tests/verify_yoloe_decode.cpp)
    target_link_libraries(verify_yoloe_decode PRIVATE perception_core)
    add_test(NAME yoloe_decode COMMAND verify_yoloe_decode)
    add_executable(verify_grayscale tests/verify_grayscale.cpp)
    target_include_directories(verify_grayscale PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(verify_grayscale PRIVATE ${OpenCV_LIBS})
    add_executable(verify_darken tests/verify_darken.cpp)
    target_include_directories(verify_darken PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(verify_darken PRIVATE ${OpenCV_LIBS})

    add_test(NAME opencv_convert COMMAND opencv_demo
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/sample.ppm"
        "${CMAKE_CURRENT_BINARY_DIR}/grayscale.png")
    set_tests_properties(opencv_convert PROPERTIES FIXTURES_SETUP grayscale_image)
    add_test(NAME opencv_verify_pixels COMMAND verify_grayscale
        "${CMAKE_CURRENT_BINARY_DIR}/grayscale.png")
    set_tests_properties(opencv_verify_pixels PROPERTIES FIXTURES_REQUIRED grayscale_image)
    add_test(NAME opencv_onnx_darken COMMAND opencv_demo
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/sample.ppm"
        "${CMAKE_CURRENT_BINARY_DIR}/darkened.png"
        "${CMAKE_CURRENT_SOURCE_DIR}/models/darken_image.onnx")
    set_tests_properties(opencv_onnx_darken PROPERTIES FIXTURES_SETUP darkened_image)
    add_test(NAME opencv_verify_darken COMMAND verify_darken
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/sample.ppm"
        "${CMAKE_CURRENT_BINARY_DIR}/darkened.png")
    set_tests_properties(opencv_verify_darken PROPERTIES FIXTURES_REQUIRED darkened_image)
    add_test(NAME opencv_missing_input COMMAND opencv_demo
        "${CMAKE_CURRENT_BINARY_DIR}/does-not-exist.png"
        "${CMAKE_CURRENT_BINARY_DIR}/unused.png")
    set_tests_properties(opencv_missing_input PROPERTIES WILL_FAIL TRUE)
    add_test(NAME opencv_missing_arguments COMMAND opencv_demo)
    set_tests_properties(opencv_missing_arguments PROPERTIES WILL_FAIL TRUE)
    add_test(NAME opencv_bad_output COMMAND opencv_demo
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/sample.ppm"
        "${CMAKE_CURRENT_BINARY_DIR}/unsupported.invalid")
    set_tests_properties(opencv_bad_output PROPERTIES WILL_FAIL TRUE)
endif()
