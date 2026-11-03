cmake_minimum_required(VERSION 3.20)
project(perception LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)
find_package(onnxruntime CONFIG REQUIRED)
find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES onnxruntime REQUIRED)

add_library(perception_core src/preprocess.cpp src/detector.cpp)
target_include_directories(perception_core PUBLIC src ${OpenCV_INCLUDE_DIRS} ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(perception_core PUBLIC
    opencv_core opencv_imgproc opencv_imgcodecs onnxruntime::onnxruntime)

add_executable(detect_image src/detect_image.cpp)
target_link_libraries(detect_image PRIVATE perception_core)

add_executable(detect_camera src/detect_camera.cpp)
target_link_libraries(detect_camera PRIVATE perception_core opencv_videoio opencv_highgui)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME camera_preview_cli
        COMMAND "${CMAKE_COMMAND}" "-DPREVIEW=$<TARGET_FILE:detect_camera>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_camera_cli.cmake")
    set_tests_properties(camera_preview_cli PROPERTIES TIMEOUT 60)
    add_executable(test_yoloe tests/test_yoloe.cpp)
    target_link_libraries(test_yoloe PRIVATE perception_core)
    add_test(NAME yoloe_contract COMMAND test_yoloe)
    # Optional real-model parity test: requires the model-prep Python environment
    # and the locally exported ONNX + manifest (neither is downloaded by CMake).
    set(SIGAIDA_TEST_PYTHON "" CACHE FILEPATH "Python interpreter with model-prep dependencies")
    if(SIGAIDA_TEST_PYTHON)
        add_test(NAME yoloe_cpp_python_parity
            COMMAND "${SIGAIDA_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/compare_cpp.py"
                --runner $<TARGET_FILE:test_yoloe> --cli $<TARGET_FILE:detect_image>
                --camera $<TARGET_FILE:detect_camera>)
        set_tests_properties(yoloe_cpp_python_parity PROPERTIES TIMEOUT 180)
    endif()
endif()
