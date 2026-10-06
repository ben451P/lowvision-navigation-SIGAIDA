#include <filesystem>
#include <iostream>
#include <onnxruntime_cxx_api.h>
#include <vector>
#include "pipeline.hpp"

int main(int argc, char *argv[]) {
    if (argc != 2 && argc != 4) {
        std::cerr << "Usage: onnx_test <model.onnx>\n";
        return 1;
    }
    const std::filesystem::path model_path{argv[1]};
    try {
        /*
        ONNX Runtime inference roadmap:

        1. Create Ort::Env and Ort::SessionOptions.
        2. Create Ort::Session to load the ONNX model.
        3. Inspect model inputs/outputs:
        - names
        - shapes
        - data types
        4. Prepare input data in std::vector<float>.
        5. Wrap the data in an Ort::Value input tensor.
        6. Call session.Run() with input/output names.
        7. Get the returned output tensor(s).
        8. Extract the output data with GetTensorMutableData<float>().
        9. Compare the output with the expected result.

        Overall:
        model load -> inspect -> prepare input -> create tensor
        -> run inference -> read output -> verify result
        */

        // Set up the environment
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "onnx_test");

        // Default configuration
        Ort::SessionOptions session_options;

        // Create the environment.
        Ort::Session session(env, model_path.c_str(), session_options);
        if (argc == 4) return runDetection(session, argv[2], argv[3]);

        // Inspect the session to check the required input and output count.

        Ort::AllocatorWithDefaultOptions allocator;

        // Checking input/output numbers
        size_t input_count{session.GetInputCount()};
        size_t output_count{session.GetOutputCount()};

        std::cout << "Inputs: " << input_count << std::endl;
        std::cout << "Outputs: " << output_count << std::endl;

        // Run through each input, get its name, tensor info, and shape requirements.
        for (size_t i{}; i < input_count; i++) {
            std::cout << "Input " << i << std::endl;

            // Check input names
            auto input_name{session.GetInputNameAllocated(i, allocator)};
            std::cout << "Name: " << input_name.get() << '\n';

            // Check input tensor info
            Ort::TypeInfo input_type_info{session.GetInputTypeInfo(i)};
            auto input_tensor_info{input_type_info.GetTensorTypeAndShapeInfo()};

            // Check input shape and store it in a vector
            std::vector<int64_t> input_shape{input_tensor_info.GetShape()};

            std::cout << "Element type enum: " << input_tensor_info.GetElementType() << '\n';

            std::cout << "Shape: ";

            for (int64_t dim : input_shape) {
                std::cout << dim << " ";
            }

            std::cout << std::endl;
        }

        // Check output then
        for (size_t i{}; i < output_count; i++) {
            std::cout << "Output " << i << std::endl;

            // Get output name
            auto output_name{session.GetOutputNameAllocated(i, allocator)};

            std::cout << "Name: " << output_name.get() << std::endl;

            // Get output tensor info
            Ort::TypeInfo output_type_info{session.GetOutputTypeInfo(i)};
            auto output_tensor_info{output_type_info.GetTensorTypeAndShapeInfo()};

            // Data type
            ONNXTensorElementDataType output_type{output_tensor_info.GetElementType()};

            std::cout << "Element type enum: " << output_type << '\n';

            // Check shape
            std::vector<int64_t> output_shape{output_tensor_info.GetShape()};

            std::cout << "Shape: ";

            for (int64_t dim : output_shape) {
                std::cout << dim << " ";
            }

            std::cout << '\n';
        }

        // Create the input tensor

        // First mock data
        std::vector<float> input_data{1.0f, 2.0f, 3.0f};

        // Define the shape
        std::vector<int64_t> input_shape{3};

        // Create where to ALLOCATE the memroy information
        Ort::MemoryInfo memory_info{
            Ort::MemoryInfo::CreateCpu( // Allocating using normal CPU memory
                OrtArenaAllocator, OrtMemTypeDefault)};

        // Create the real tensor
        Ort::Value input_tensor{Ort::Value::CreateTensor<float>( // Tensor are float
            memory_info,                                         // Where to allocate
            input_data.data(),                                   // Pointer to the first element
            input_data.size(), input_shape.data(), input_shape.size())};

        // Run it

        // First setup the vector of input
        const char *input_names[]{"x"};
        const char *output_names[]{"y"};

        // Run it and return the result into the output tensor.
        auto output_tensors{
            session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1)};

        // Check the output shape before reading its three values.
        if (output_tensors[0].GetTensorTypeAndShapeInfo().GetShape() != input_shape) {
            std::cerr << "Unexpected output shape\n";
            return 1;
        }

        const float *output_data{output_tensors[0].GetTensorData<float>()};
        const std::vector<float> expected_output{2.0f, 4.0f, 6.0f};

        std::cout << "Output: ";
        for (size_t i{}; i < expected_output.size(); ++i) {
            std::cout << output_data[i] << (i + 1 == expected_output.size() ? '\n' : ' ');
            if (output_data[i] != expected_output[i]) {
                std::cerr << "Unexpected output value at index " << i << '\n';
                return 1;
            }
        }
        std::cout << "Output matches expected [2, 4, 6]\n";
    } catch (const Ort::Exception &e) { // Catch possible errors.
        std::cerr << "ONNX Runtime error: " << e.what() << '\n';

        return 1;
    } catch (const cv::Exception &e) {
        std::cerr << "OpenCV error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
