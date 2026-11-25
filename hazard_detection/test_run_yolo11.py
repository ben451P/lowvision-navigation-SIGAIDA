"""Protect checkpoint class remapping and unknown-distance inference behavior."""
import unittest

from run_yolo11 import detection_record, resolve_target_classes


class InferenceSchemaTests(unittest.TestCase):
    def test_coco_and_five_class_checkpoints_use_their_own_indices(self):
        baseline = {24: "backpack", 28: "suitcase", 56: "chair", 57: "couch", 60: "dining table", 0: "person"}
        fine_tuned = {0: "backpack", 1: "suitcase", 2: "chair", 3: "couch", 4: "dining table"}
        self.assertEqual(resolve_target_classes(baseline)[56], "chair")
        self.assertEqual(resolve_target_classes(fine_tuned)[2], "chair")
        self.assertNotIn(56, resolve_target_classes(fine_tuned))
        self.assertNotIn(0, resolve_target_classes(baseline))

    def test_missing_or_duplicate_target_labels_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "missing required classes"):
            resolve_target_classes({0: "chair"})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            resolve_target_classes({0: "chair", 1: "Chair"})

    def test_original_pixel_boxes_and_unknown_metric_distance(self):
        detection = detection_record(2, "chair", 0.875, [40, 60, 60, 90], 100, 100)
        self.assertEqual(detection["class_id"], 2)
        self.assertEqual(detection["bbox_xyxy_px"], [40, 60, 60, 90])
        self.assertEqual(detection["bbox_normalized_xyxy"], [0.4, 0.6, 0.6, 0.9])
        self.assertEqual(detection["image_direction"], "center")
        self.assertIsNone(detection["distance_m"])
        self.assertEqual(detection["distance_status"], "unknown_no_metric_depth")


if __name__ == "__main__":
    unittest.main()
