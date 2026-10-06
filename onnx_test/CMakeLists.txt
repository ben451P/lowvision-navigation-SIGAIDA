cmake_minimum_required(VERSION 3.20)
project(onnx_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(onnxruntime CONFIG REQUIRED)
find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES onnxruntime
    REQUIRED)
add_executable(opencv_demo src/opencv_demo.cpp)
target_include_directories(opencv_demo PRIVATE ${OpenCV_INCLUDE_DIRS} ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(opencv_demo PRIVATE ${OpenCV_LIBS} onnxruntime::onnxruntime)

option(BUILD_ONNX_TEST "Build the ONNX Runtime inference demo" ON)
if(BUILD_ONNX_TEST)
    find_package(Threads REQUIRED)
    add_executable(onnx_test src/main.cpp)
    target_include_directories(onnx_test PRIVATE ${ONNXRUNTIME_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(onnx_test PRIVATE onnxruntime::onnxruntime ${OpenCV_LIBS})
endif()

include(CTest)
if(BUILD_TESTING)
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
    if(BUILD_ONNX_TEST)
        add_test(NAME onnx_inference COMMAND onnx_test
            "${CMAKE_CURRENT_SOURCE_DIR}/models/model.onnx")
    endif()
endif()
