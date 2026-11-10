Hazard Detection — Week 6 Update

What it does: Takes object detections from the perception pipeline and decides which are hazards. For each hazard it reports where the object is (left, center, or right), whether it’s in the user’s walking path, and how close it is (near, medium, or far).

Input (per frame): image width and height in pixels, plus a list of detections. Each detection has a class name, a confidence from 0 to 1, a bounding box [x1, y1, x2, y2] in pixels with the origin at the top-left, and an optional depth in meters.

Output: a list of hazards sorted most urgent first. Each hazard has its class, confidence, bounding box, direction, in-path flag, proximity, and distance in meters (null if no depth was given).

Hazard classes: chair, couch, dining table, backpack, suitcase.

How proximity works: if depth is provided, we use it (under 1 m is near, 1–2.5 m is medium, beyond that is far). Without depth, we estimate from the box’s position and size in the frame. This assumes the phone is held roughly level and the object is on the floor.

Status: logic done and tested on mock data (10 edge-case tests pass). Live demo and ONNX speed comparison are in progress (Caden).

Code: hazard/ folder on hazard_detection/main. Run python hazard_filter.py for an example and python test_hazard_filter.py for the tests.

Questions for other teams:

Perception: What format are your detections in? Will your class list include our five classes?
Spatial mapping: Can you attach a depth value to each detection?
iOS: What do you need from us to trigger haptics? Is the single most urgent hazard enough?

Known limitations: proximity without depth is a rough guess, and the thresholds haven’t been tuned on real video yet.
