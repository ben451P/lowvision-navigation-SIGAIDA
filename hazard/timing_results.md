# YOLO11n timing: PyTorch vs ONNX Runtime

Output of `python export_and_time.py` (image: Ultralytics built-in sample `bus.jpg`, imgsz 640).
Run on macOS (Apple Silicon), Python 3.9.6, ultralytics 8.4.209, torch 2.8.0, onnxruntime 1.19.2 (CPUExecutionProvider).

Median over 50 runs (milliseconds)

```
model           preprocess   inference  postprocess    total
PyTorch                2.4        61.0          0.8     64.2
ONNX Runtime           4.8       130.0          1.6    136.4
```
