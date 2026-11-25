"""Hazard filter: turns object detections into hazard information.

INPUT (one camera frame):
{
  "image_w": 640, "image_h": 480,
  "detections": [
    {"class": "chair", "conf": 0.82, "bbox": [x1, y1, x2, y2], "depth_m": null}
  ]
}
  - bbox is in pixels, origin at the top-left corner of the image
  - conf is 0 to 1
  - depth_m is distance in meters if the spatial team can provide it, otherwise null

OUTPUT:
{
  "hazards": [
    {"class": "chair", "conf": 0.82, "bbox": [...], "direction": "center",
     "in_path": true, "proximity": "near", "distance_m": null}
  ]
}
  - direction: "left" | "center" | "right" (which third of the frame)
  - in_path: does the object overlap the central walking corridor
  - proximity: "near" | "medium" | "far"
  - hazards are sorted most urgent first (in path, then nearest, then most confident)

Known limitations:
  - Without depth, proximity is a rough guess from where the box sits in the frame.
    It assumes the camera is held roughly level at chest height and the object is on the floor.
  - All thresholds below are first guesses and should be tuned on real video.
"""

import json
import sys

HAZARD_CLASSES = {"chair", "couch", "dining table", "backpack", "suitcase"}
MIN_CONF = 0.25
CORRIDOR = (0.30, 0.70)  # middle 40% of the image width counts as the walking path


def _direction(center_x, image_w):
    if center_x < image_w / 3:
        return "left"
    if center_x > 2 * image_w / 3:
        return "right"
    return "center"


def _proximity(bbox, image_h, depth_m):
    if depth_m is not None:
        if depth_m < 1.0:
            return "near"
        if depth_m < 2.5:
            return "medium"
        return "far"
    # No depth: objects closer to the user sit lower in the frame and look taller.
    bottom = bbox[3] / image_h
    height = (bbox[3] - bbox[1]) / image_h
    if bottom > 0.85 or height > 0.6:
        return "near"
    if bottom > 0.60:
        return "medium"
    return "far"


def find_hazards(frame):
    w, h = frame["image_w"], frame["image_h"]
    hazards = []
    for d in frame["detections"]:
        if d["class"] not in HAZARD_CLASSES or d["conf"] < MIN_CONF:
            continue
        x1, y1, x2, y2 = d["bbox"]
        depth = d.get("depth_m")
        hazards.append({
            "class": d["class"],
            "conf": round(d["conf"], 3),
            "bbox": [x1, y1, x2, y2],
            "direction": _direction((x1 + x2) / 2, w),
            "in_path": x2 > CORRIDOR[0] * w and x1 < CORRIDOR[1] * w,
            "proximity": _proximity(d["bbox"], h, depth),
            "distance_m": depth,
        })
    rank = {"near": 0, "medium": 1, "far": 2}
    hazards.sort(key=lambda z: (not z["in_path"], rank[z["proximity"]], -z["conf"]))
    return {"hazards": hazards}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "mock_frame.json"
    with open(path) as f:
        frame = json.load(f)
    print(json.dumps(find_hazards(frame), indent=2))
