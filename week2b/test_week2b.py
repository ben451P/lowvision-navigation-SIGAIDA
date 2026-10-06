"""Meaningful unit checks for evaluation and candidate schema; run with unittest."""
import unittest

from evaluate import candidate_from_box, iou, match_detections, score_counts


class EvaluationTests(unittest.TestCase):
    def test_iou_and_degenerate_boxes(self):
        self.assertEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)
        self.assertEqual(iou([0, 0, 0, 0], [0, 0, 0, 0]), 0)
        self.assertEqual(iou([0, 0, 10, 10], [20, 20, 30, 30]), 0)

    def test_duplicate_predictions_and_wrong_classes(self):
        truth = [{"class_id": 56, "bbox_xyxy_px": [0, 0, 10, 10]}, {"class_id": 24, "bbox_xyxy_px": [20, 20, 30, 30]}]
        predictions = [
            {"class_id": 56, "confidence": 0.3, "bbox_xyxy_px": [0, 0, 10, 10]},
            {"class_id": 56, "confidence": 0.9, "bbox_xyxy_px": [0, 0, 10, 10]},
            {"class_id": 28, "confidence": 0.8, "bbox_xyxy_px": [20, 20, 30, 30]},
        ]
        result = match_detections(predictions, truth)
        self.assertEqual(result["overall"], {"tp": 1, "fp": 2, "fn": 1, "ground_truth_count": 2})
        chair_matches = [row for row in result["matches"] if row["class_id"] == 56]
        self.assertEqual(chair_matches[0]["prediction_index"], 1)
        self.assertEqual(chair_matches[0]["outcome"], "TP")
        self.assertEqual(chair_matches[1]["outcome"], "FP")

    def test_unknown_distance_direction_and_attention(self):
        candidate = candidate_from_box(56, 0.9, [40, 60, 60, 90], 100, 100)
        self.assertIsNone(candidate["distance_m"])
        self.assertEqual(candidate["image_direction"], "center")
        self.assertEqual(candidate["bbox_normalized_xyxy"], [0.4, 0.6, 0.6, 0.9])
        self.assertTrue(candidate["attention_proxy"]["overlaps_lower_center_rectangle"])
        self.assertIn("does not establish", candidate["attention_proxy"]["interpretation"])
        outside = candidate_from_box(24, 0.5, [0, 0, 10, 10], 100, 100)
        self.assertFalse(outside["attention_proxy"]["overlaps_lower_center_rectangle"])
        self.assertEqual(outside["image_direction"], "left")

    def test_missing_denominators_are_unknown(self):
        result = score_counts({"tp": 0, "fp": 0, "fn": 0, "ground_truth_count": 0})
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["f1"])


if __name__ == "__main__":
    unittest.main()
