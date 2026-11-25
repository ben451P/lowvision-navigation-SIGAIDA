"""Export YOLO11n to ONNX and compare speed against the PyTorch version.

Usage:
  python export_and_time.py              # uses a built-in sample image
  python export_and_time.py my_room.jpg  # uses your own image
"""

import statistics
import sys

from ultralytics import YOLO
from ultralytics.utils import ASSETS

image = sys.argv[1] if len(sys.argv) > 1 else str(ASSETS / "bus.jpg")
RUNS = 50

onnx_path = YOLO("yolo11n.pt").export(format="onnx", imgsz=640)
print(f"Exported: {onnx_path}\n")


def time_model(path):
    model = YOLO(path, task="detect")
    for _ in range(5):  # warm-up runs, not counted
        model(image, verbose=False)
    pre, inf, post = [], [], []
    for _ in range(RUNS):
        s = model(image, verbose=False)[0].speed
        pre.append(s["preprocess"])
        inf.append(s["inference"])
        post.append(s["postprocess"])
    return statistics.median(pre), statistics.median(inf), statistics.median(post)


print(f"Median over {RUNS} runs on {image} (milliseconds)")
print(f'{"model":<14}{"preprocess":>12}{"inference":>12}{"postprocess":>13}{"total":>9}')
for name, path in [("PyTorch", "yolo11n.pt"), ("ONNX Runtime", onnx_path)]:
    p, i, q = time_model(path)
    print(f"{name:<14}{p:>12.1f}{i:>12.1f}{q:>13.1f}{p + i + q:>9.1f}")
