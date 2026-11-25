Hazard Detection — Latest Update

What it does: Takes object detections from the perception pipeline and decides which are hazards. For each hazard it reports where the object is (left, center, or right), whether it’s in the user’s walking path, and how close it is (near, medium, or far).

Input (per frame): image width and height in pixels, plus a list of detections. Each detection has a class name, a confidence from 0 to 1, a bounding box [x1, y1, x2, y2] in pixels with the origin at the top-left, and an optional depth in meters.

Output: a list of hazards sorted most urgent first. Each hazard has its class, confidence, bounding box, direction, in-path flag, proximity, and distance in meters (null if no depth was given).

Hazard classes: chair, couch, dining table, backpack, suitcase.

How proximity works: if depth is provided, we use it (under 1 m is near, 1–2.5 m is medium, beyond that is far). Without depth, we estimate from the box’s position and size in the frame. This assumes the phone is held roughly level and the object is on the floor.

Status: logic done and tested on mock data (10 edge-case tests pass). YOLO11n exported to ONNX and timed on an Apple Silicon Mac (median of 50 runs):

Model	Preprocess	Inference	Postprocess	Total (ms)
PyTorch	2.4	61.0	0.8	64.2
ONNX Runtime (default CPU)	4.8	130.0	1.6	136.4

Finding: ONNX Runtime was about 2× slower than PyTorch using its default CPU settings. Since the C++ team plans to use ONNX Runtime, this is worth investigating before deploying on the iPhone. A likely next step is testing ONNX Runtime’s CoreML option, which can use Apple’s hardware acceleration. Live demo on real household video is in progress (Caden).

Code: hazard/ folder on hazard_detection/main. Run python hazard_filter.py for an example and python test_hazard_filter.py for the tests.

Questions for other teams:

Perception: What format are your detections in? Will your class list include our five classes?
Spatial mapping: Can you attach a depth value to each detection?
iOS: What do you need from us to trigger haptics? Is the single most urgent hazard enough?

Known limitations: proximity without depth is a rough guess, and the thresholds haven’t been tuned on real video yet.
