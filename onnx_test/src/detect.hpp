// detect.hpp -- everything after preprocessing:
//   std::vector<float> -> ORT tensor -> session.Run() -> parse -> NMS -> draw
//
// Assumes a YOLOv8-style output: shape [1, 4 + numClasses, numCandidates]
//   rows 0-3 = cx, cy, w, h (in model-input pixels), rows 4.. = class scores (no objectness).
// For YOLOv5 ([1, N, 5 + numClasses], with objectness) see the note in the parse loop in detect().
#pragma once
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>  // rectangle, putText
#include <algorithm>            // std::max, std::sort
#include <numeric>              // std::iota
#include <cstdint>              // int64_t
#include <cstdio>               // snprintf
#include <string>
#include <vector>

struct Detection {
    cv::Rect box;      // in ORIGINAL image coordinates
    float conf;
    int classId;
};

// inputData: your preprocessed CHW float buffer (size = 1*3*inH*inW). Must stay alive during Run().
inline std::vector<Detection> detect(Ort::Session& session,
                                     std::vector<float>& inputData,
                                     int inW, int inH,          // model input size you resized to
                                     int origW, int origH,      // original image size
                                     float confThresh = 0.4f,
                                     float nmsThresh = 0.45f) {
    // ---- std::vector<float> -> ORT tensor (wraps the buffer, no copy) ----
    std::vector<int64_t> shape = {1, 3, inH, inW};
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(
        mem, inputData.data(), inputData.size(), shape.data(), shape.size());

    // ---- session.Run() ----
    Ort::AllocatorWithDefaultOptions alloc;
    auto inName = session.GetInputNameAllocated(0, alloc);
    auto outName = session.GetOutputNameAllocated(0, alloc);
    const char* inNames[] = {inName.get()};
    const char* outNames[] = {outName.get()};
    auto outputs = session.Run(Ort::RunOptions{nullptr}, inNames, &input, 1, outNames, 1);

    // ---- output tensor ----
    const float* out = outputs[0].GetTensorData<float>();
    auto outShape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();  // e.g. {1, 84, 8400}
    const int numFields = static_cast<int>(outShape[1]);     // 4 + numClasses
    const int numCands = static_cast<int>(outShape[2]);      // 8400 for 640x640
    const int numClasses = numFields - 4;

    // ---- parse + confidence filter + convert coords back to original image ----
    // NOTE: plain resize (no letterbox), so scale x and y independently.
    // If you letterbox, subtract the padding and divide by the single scale instead.
    const float sx = static_cast<float>(origW) / inW;
    const float sy = static_cast<float>(origH) / inH;

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;

    for (int i = 0; i < numCands; ++i) {
        // Layout is [field][candidate], so field f of candidate i is out[f * numCands + i].
        // (YOLOv5 is [candidate][field]: out[i * numFields + f], score = objectness * classScore.)
        int bestClass = 0;
        float bestScore = 0.f;
        for (int c = 0; c < numClasses; ++c) {
            float s = out[(4 + c) * numCands + i];
            if (s > bestScore) { bestScore = s; bestClass = c; }
        }
        if (bestScore < confThresh) continue;

        float cx = out[0 * numCands + i], cy = out[1 * numCands + i];
        float w = out[2 * numCands + i], h = out[3 * numCands + i];

        int x1 = static_cast<int>((cx - w / 2) * sx);
        int y1 = static_cast<int>((cy - h / 2) * sy);
        int bw = static_cast<int>(w * sx);
        int bh = static_cast<int>(h * sy);

        cv::Rect box = cv::Rect(x1, y1, bw, bh) & cv::Rect(0, 0, origW, origH);  // clamp to image
        if (box.area() <= 0) continue;
        boxes.push_back(box);
        scores.push_back(bestScore);
        classIds.push_back(bestClass);
    }

    // ---- non-max suppression (removes overlapping duplicates) ----
    // Greedy, class-agnostic: highest score first, drop anything overlapping a kept box too much.
    // (Hand-written so we only need OpenCV core/imgproc, not the dnn module.)
    std::vector<int> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<int> keep;
    for (int i : order) {
        bool suppressed = false;
        for (int k : keep) {
            float inter = static_cast<float>((boxes[i] & boxes[k]).area());
            float uni = static_cast<float>(boxes[i].area() + boxes[k].area()) - inter;
            if (uni > 0.f && inter / uni > nmsThresh) { suppressed = true; break; }
        }
        if (!suppressed) keep.push_back(i);
    }

    std::vector<Detection> dets;
    for (int idx : keep) dets.push_back({boxes[idx], scores[idx], classIds[idx]});
    return dets;
}

// ---- OpenCV: draw box + label ----
inline void drawDetections(cv::Mat& img, const std::vector<Detection>& dets,
                           const std::vector<std::string>& classNames = {}) {
    for (const auto& d : dets) {
        cv::rectangle(img, d.box, cv::Scalar(0, 255, 0), 2);

        std::string name = (d.classId < (int)classNames.size()) ? classNames[d.classId]
                                                                 : "class " + std::to_string(d.classId);
        char buf[64];
        snprintf(buf, sizeof(buf), "%s %.2f", name.c_str(), d.conf);
        std::string label = buf;

        int base = 0;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &base);
        int y = std::max(d.box.y, ts.height + 4);
        cv::rectangle(img, cv::Rect(d.box.x, y - ts.height - 4, ts.width + 4, ts.height + 4),
                      cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(img, label, cv::Point(d.box.x + 2, y - 3),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }
}
