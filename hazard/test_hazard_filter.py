"""Edge-case tests for hazard_filter.py.

Run with:  python test_hazard_filter.py
(also works with pytest if you have it installed)
"""

from hazard_filter import find_hazards

W, H = 640, 480


def frame(*dets):
    return {"image_w": W, "image_h": H, "detections": list(dets)}


def det(cls="chair", conf=0.8, bbox=(250, 200, 390, 470), depth=None):
    return {"class": cls, "conf": conf, "bbox": list(bbox), "depth_m": depth}


def test_empty_frame():
    assert find_hazards(frame()) == {"hazards": []}


def test_ignores_non_hazard_classes():
    assert find_hazards(frame(det(cls="person"), det(cls="tv")))["hazards"] == []


def test_ignores_low_confidence():
    assert find_hazards(frame(det(conf=0.10)))["hazards"] == []


def test_directions():
    left = det(bbox=(0, 200, 100, 300))
    center = det(bbox=(270, 200, 370, 300))
    right = det(bbox=(540, 200, 640, 300))
    dirs = sorted(z["direction"] for z in find_hazards(frame(left, center, right))["hazards"])
    assert dirs == ["center", "left", "right"]


def test_corridor_boundary():
    # Corridor starts at 0.30 * 640 = 192 px. Touching the line exactly does not count.
    touching = find_hazards(frame(det(bbox=(100, 200, 192, 300))))["hazards"][0]
    crossing = find_hazards(frame(det(bbox=(100, 200, 193, 300))))["hazards"][0]
    assert touching["in_path"] is False
    assert crossing["in_path"] is True


def test_huge_box_is_near_center_in_path():
    z = find_hazards(frame(det(bbox=(0, 0, W, H))))["hazards"][0]
    assert (z["direction"], z["in_path"], z["proximity"]) == ("center", True, "near")


def test_depth_overrides_box_guess():
    # Box looks near (bottom of frame) but depth says 3 m away.
    z = find_hazards(frame(det(bbox=(250, 300, 390, 470), depth=3.0)))["hazards"][0]
    assert z["proximity"] == "far"
    assert z["distance_m"] == 3.0


def test_depth_thresholds():
    cases = {0.5: "near", 1.0: "medium", 2.4: "medium", 2.5: "far"}
    for depth, expected in cases.items():
        z = find_hazards(frame(det(depth=depth)))["hazards"][0]
        assert z["proximity"] == expected, (depth, z["proximity"])


def test_missing_depth_key_is_ok():
    d = det()
    del d["depth_m"]
    assert find_hazards(frame(d))["hazards"][0]["distance_m"] is None


def test_sorting_in_path_first_then_nearest():
    off_path_near = det(cls="backpack", bbox=(0, 380, 100, 470))
    in_path_far = det(cls="couch", bbox=(250, 100, 390, 200))
    in_path_near = det(cls="chair", bbox=(250, 300, 390, 470))
    order = [z["class"] for z in
             find_hazards(frame(off_path_near, in_path_far, in_path_near))["hazards"]]
    assert order == ["chair", "couch", "backpack"]


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
