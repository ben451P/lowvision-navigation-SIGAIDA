cmake_minimum_required(VERSION 3.20)

# Select dependency features before project() loads the vcpkg toolchain.
# The library resuable for different platforms would always be built.
# The windows demo and the tests are optional.
option(SIGAIDA_BUILD_DEMOS "Build desktop image and camera demos" ON)
if(SIGAIDA_BUILD_DEMOS)
    list(APPEND VCPKG_MANIFEST_FEATURES desktop-demos)
endif()
project(perception LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)
set(perception_opencv_components core imgproc)
if(SIGAIDA_BUILD_DEMOS OR BUILD_TESTING)
    list(APPEND perception_opencv_components imgcodecs)
endif()
if(SIGAIDA_BUILD_DEMOS)
    list(APPEND perception_opencv_components videoio highgui)
endif()
find_package(OpenCV CONFIG REQUIRED COMPONENTS ${perception_opencv_components})
find_package(onnxruntime CONFIG REQUIRED)
find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES onnxruntime REQUIRED)

add_library(perception_core src/preprocess.cpp src/detector.cpp src/app_result.cpp)
target_include_directories(perception_core PUBLIC src ${OpenCV_INCLUDE_DIRS} ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(perception_core PUBLIC
    opencv_core opencv_imgproc onnxruntime::onnxruntime)

if(SIGAIDA_BUILD_DEMOS)
    add_executable(detect_worker src/detect_worker.cpp)
    target_link_libraries(detect_worker PRIVATE perception_core opencv_imgcodecs)

    add_executable(detect_image src/detect_image.cpp)
    target_link_libraries(detect_image PRIVATE perception_core opencv_imgcodecs)

    add_executable(detect_camera src/detect_camera.cpp)
    target_link_libraries(detect_camera PRIVATE
        perception_core opencv_imgcodecs opencv_videoio opencv_highgui)
endif()

if(BUILD_TESTING)
    if(SIGAIDA_BUILD_DEMOS)
        add_test(NAME camera_preview_cli
            COMMAND "${CMAKE_COMMAND}" "-DPREVIEW=$<TARGET_FILE:detect_camera>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_camera_cli.cmake")
        set_tests_properties(camera_preview_cli PROPERTIES TIMEOUT 60)
    endif()
    add_executable(test_yoloe tests/test_yoloe.cpp)
    target_link_libraries(test_yoloe PRIVATE perception_core opencv_imgcodecs)
    add_test(NAME yoloe_contract COMMAND test_yoloe)
    add_executable(test_app_result tests/test_app_result.cpp)
    target_link_libraries(test_app_result PRIVATE perception_core)
    add_test(NAME app_result_contract COMMAND test_app_result)
    # Optional real-model parity test: requires the model-prep Python environment
    # and the locally exported ONNX + manifest (neither is downloaded by CMake).
    set(SIGAIDA_TEST_PYTHON "" CACHE FILEPATH "Python interpreter with model-prep dependencies")
    option(SIGAIDA_TEST_ALLOW_LEGACY "Validate the supported 15-class deployment export" OFF)
    set(sigaida_parity_options)
    if(SIGAIDA_TEST_ALLOW_LEGACY)
        list(APPEND sigaida_parity_options --allow-legacy)
    endif()
    if(SIGAIDA_TEST_PYTHON AND SIGAIDA_BUILD_DEMOS)
        add_test(NAME yoloe_cpp_python_parity
            COMMAND "${SIGAIDA_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/compare_cpp.py"
                --runner $<TARGET_FILE:test_yoloe> --cli $<TARGET_FILE:detect_image>
                --camera $<TARGET_FILE:detect_camera> ${sigaida_parity_options})
        set_tests_properties(yoloe_cpp_python_parity PROPERTIES TIMEOUT 180)
    elseif(SIGAIDA_TEST_PYTHON)
        message(STATUS "Skipping C++/Python CLI parity: SIGAIDA_BUILD_DEMOS is OFF")
    endif()
endif()

# Exercise the exact portable iOS runtime on the host, including team spatial code.
option(SIGAIDA_TEST_MOBILE "Build native iPad pipeline tests" OFF)
if(BUILD_TESTING AND SIGAIDA_TEST_MOBILE)
    find_package(SQLite3 REQUIRED)
    set(MOBILE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../LowVisionApplication")
    set(MOBILE_BACKEND "${MOBILE_ROOT}/ios/BlindNavigator/Backend")
    add_library(mobile_pipeline
        ${MOBILE_BACKEND}/NavigatorBackend.cpp
        ${MOBILE_BACKEND}/MobilePipeline.cpp
        ${MOBILE_BACKEND}/PersonalRecognition.cpp
        ../spatial/spatial.cpp ../spatial/database.cpp ../spatial/companion_bridge.cpp)
    target_include_directories(mobile_pipeline PUBLIC ${MOBILE_BACKEND} ../spatial)
    target_link_libraries(mobile_pipeline PUBLIC perception_core opencv_imgcodecs SQLite3::SQLite3)
    add_executable(test_mobile_frames ${MOBILE_ROOT}/tests/backend_contract_tests.cpp)
    target_link_libraries(test_mobile_frames PRIVATE mobile_pipeline)
    add_test(NAME mobile_frame_contract COMMAND test_mobile_frames)
    add_executable(test_mobile_pipeline ${MOBILE_ROOT}/tests/mobile_pipeline_tests.cpp)
    target_link_libraries(test_mobile_pipeline PRIVATE mobile_pipeline)
    add_test(NAME mobile_pipeline_contract COMMAND test_mobile_pipeline "${CMAKE_CURRENT_SOURCE_DIR}/../spatial/schema.sql")
    add_executable(test_mobile_models ${MOBILE_ROOT}/tests/mobile_model_tests.cpp)
    target_link_libraries(test_mobile_models PRIVATE mobile_pipeline)
    foreach(test_target test_mobile_frames test_mobile_pipeline test_mobile_models)
        if(MSVC)
            target_compile_options(${test_target} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${test_target} PRIVATE -UNDEBUG)
        endif()
    endforeach()
    if(EXISTS "${MOBILE_ROOT}/ios/BlindNavigator/Resources/personal_encoder.onnx")
        add_test(NAME mobile_real_models COMMAND test_mobile_models "${MOBILE_ROOT}/ios/BlindNavigator/Resources")
        set_tests_properties(mobile_real_models PROPERTIES TIMEOUT 180)
    endif()
endif()
