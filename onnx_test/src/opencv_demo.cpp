#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <onnxruntime_cxx_api.h>

#include <filesystem>
#include <iostream>
#include <vector>

int main(int argc, char *argv[]) {
    if (argc != 3 && argc != 4) {
        std::cerr << "Usage: opencv_demo <input-image> <output-image> [model.onnx]\n";
        return 1;
    }
    try {
        const cv::Mat input = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (input.empty()) {
            std::cerr << "Could not load image: " << argv[1] << '\n';
            return 1;
        }
        if (argc == 4) {
            Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "opencv_demo");
            Ort::SessionOptions session_options;
            const std::filesystem::path model_path{argv[3]};
            Ort::Session session(env, model_path.c_str(), session_options);
            std::cout << "Loaded ONNX model: " << model_path.string() << '\n';

            constexpr int width = 32;
            constexpr int height = 32;
            const std::vector<int64_t> shape{1, 3, height, width};
            if (session.GetInputCount() != 1 || session.GetOutputCount() != 1 ||
                session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape() != shape ||
                session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType() !=
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                std::cerr << "Expected one float32 input and output with input shape [1, 3, 32, 32]\n";
                return 1;
            }

            cv::Mat resized, rgb, normalized;
            cv::resize(input, resized, cv::Size(width, height));
            cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
            rgb.convertTo(normalized, CV_32FC3, 1.0 / 255.0);

            std::vector<float> chw(3 * height * width);
            std::vector<cv::Mat> planes;
            for (int c = 0; c < 3; ++c)
                planes.emplace_back(height, width, CV_32F, chw.data() + c * height * width);
            cv::split(normalized, planes);

            Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value tensor = Ort::Value::CreateTensor<float>(
                memory, chw.data(), chw.size(), shape.data(), shape.size());
            Ort::AllocatorWithDefaultOptions allocator;
            auto input_name = session.GetInputNameAllocated(0, allocator);
            auto output_name = session.GetOutputNameAllocated(0, allocator);
            const char *input_names[]{input_name.get()};
            const char *output_names[]{output_name.get()};
            auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1,
                                       output_names, 1);
            auto output_info = outputs[0].GetTensorTypeAndShapeInfo();
            if (output_info.GetShape() != shape ||
                output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                output_info.GetElementCount() != chw.size()) {
                std::cerr << "Unexpected output tensor shape or type\n";
                return 1;
            }

            float *output_data = outputs[0].GetTensorMutableData<float>();
            std::vector<cv::Mat> output_planes;
            for (int c = 0; c < 3; ++c)
                output_planes.emplace_back(height, width, CV_32F,
                                           output_data + c * height * width);
            cv::Mat output_rgb, output_bgr, output_image;
            cv::merge(output_planes, output_rgb);
            cv::cvtColor(output_rgb, output_bgr, cv::COLOR_RGB2BGR);
            output_bgr.convertTo(output_image, CV_8UC3, 255.0);
            if (!cv::imwrite(argv[2], output_image)) {
                std::cerr << "Could not save image: " << argv[2] << '\n';
                return 1;
            }
            std::cout << "Ran ONNX tensor [1, 3, 32, 32] (" << chw.size()
                      << " floats); saved 32x32 image to " << argv[2] << '\n';
            return 0;
        }
        cv::Mat grayscale;
        cv::cvtColor(input, grayscale, cv::COLOR_BGR2GRAY);
        if (!cv::imwrite(argv[2], grayscale)) {
            std::cerr << "Could not save image: " << argv[2] << '\n';
            return 1;
        }
        std::cout << "Saved " << grayscale.cols << "x" << grayscale.rows << " grayscale image to "
                  << argv[2] << '\n';
    } catch (const cv::Exception &error) {
        std::cerr << "OpenCV error: " << error.what() << '\n';
        return 1;
    } catch (const Ort::Exception &error) {
        std::cerr << "ONNX Runtime error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
