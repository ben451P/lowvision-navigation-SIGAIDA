"""Live hazard demo: YOLO11n detections -> hazard_filter -> boxes drawn on screen.

Usage:
  python live_demo.py              # use webcam
  python live_demo.py room.mp4     # use a video file
Press q to quit.
"""

import sys

import cv2
from ultralytics import YOLO

from hazard_filter import CORRIDOR, find_hazards

source = sys.argv[1] if len(sys.argv) > 1 else 0
model = YOLO("yolo11n.pt")  # downloads automatically the first time
cap = cv2.VideoCapture(source)

while True:
    ok, img = cap.read()
    if not ok:
        break
    h, w = img.shape[:2]

    result = model(img, conf=0.25, verbose=False)[0]
    detections = [
        {"class": result.names[int(c)], "conf": float(s), "bbox": b, "depth_m": None}
        for b, s, c in zip(result.boxes.xyxy.tolist(),
                           result.boxes.conf.tolist(),
                           result.boxes.cls.tolist())
    ]
    hazards = find_hazards({"image_w": w, "image_h": h, "detections": detections})["hazards"]

    # Walking corridor lines
    for frac in CORRIDOR:
        x = int(frac * w)
        cv2.line(img, (x, 0), (x, h), (255, 255, 0), 1)

    # Red = in path, orange = not in path
    for z in hazards:
        x1, y1, x2, y2 = map(int, z["bbox"])
        color = (0, 0, 255) if z["in_path"] else (0, 165, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f'{z["class"]} {z["direction"]} {z["proximity"]}'
        cv2.putText(img, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    top = f'TOP: {hazards[0]["class"]} {hazards[0]["direction"]} {hazards[0]["proximity"]}' if hazards else "No hazards"
    cv2.putText(img, top, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(img, f'{result.speed["inference"]:.0f} ms', (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Hazard demo", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
