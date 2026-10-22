"""Input checks that run without downloading a model or installing ML libraries."""

import tempfile
from pathlib import Path
import unittest

from pipeline import parse_prompts, run_pipeline, validate_settings


class InputTests(unittest.TestCase):
    def test_multiword_descriptions_keep_order_and_remove_duplicates(self):
        self.assertEqual(parse_prompts(" chair, bath towel, CHAIR, hat, "),
                         ["chair", "bath towel", "hat"])

    def test_blank_prompts_fail_before_model_download(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            run_pipeline("unused.jpg", " , ")

    def test_invalid_thresholds(self):
        for value in [0, -0.1, 1.1, float("nan"), float("inf")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_settings(value, 640)
        validate_settings(0.25, 640)

    def test_invalid_size(self):
        for size in [0, -32, 639]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                validate_settings(0.25, size)

    def test_missing_photo_fails_before_model_download(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "Photo not found"):
                run_pipeline(Path(directory) / "missing.jpg")


if __name__ == "__main__":
    unittest.main()
