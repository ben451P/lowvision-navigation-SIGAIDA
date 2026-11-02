cmake_minimum_required(VERSION 3.20)
project(perception LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(onnxruntime CONFIG REQUIRED)
find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES onnxruntime REQUIRED)

add_library(perception_core src/preprocess.cpp src/detector.cpp)
target_include_directories(perception_core PUBLIC src ${OpenCV_INCLUDE_DIRS} ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(perception_core PUBLIC ${OpenCV_LIBS} onnxruntime::onnxruntime)

add_executable(detect_image src/detect_image.cpp)
target_link_libraries(detect_image PRIVATE perception_core)

include(CTest)
