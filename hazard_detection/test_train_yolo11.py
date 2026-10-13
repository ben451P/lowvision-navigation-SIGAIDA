"""Checks that training rejects label/split mistakes before fitting a model."""
import tempfile
import unittest
from pathlib import Path

import yaml

from train_yolo11 import CLASS_NAMES, validate_dataset


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for split, image_id in (("train", "000000000001"), ("val", "000000000002")):
            images = self.root / "images" / split
            labels = self.root / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            (images / f"{image_id}.jpg").write_bytes(b"fixture")
            (labels / f"{image_id}.txt").write_text("".join(f"{i} 0.5 0.5 0.2 0.2\n" for i in range(5)))
        self.data = self.root / "data.yaml"
        self.config = {"path": str(self.root), "train": "images/train", "val": "images/val", "names": CLASS_NAMES}
        self.write_config()

    def write_config(self):
        self.data.write_text(yaml.safe_dump(self.config), encoding="utf-8")

    def test_valid_splits_and_class_counts(self):
        result = validate_dataset(self.data)
        self.assertEqual(result["train"]["images"], 1)
        self.assertEqual(result["val"]["boxes_by_class"], dict.fromkeys(CLASS_NAMES, 1))

    def test_class_mapping_must_not_be_swapped(self):
        self.config["names"] = list(reversed(CLASS_NAMES))
        self.write_config()
        with self.assertRaisesRegex(ValueError, "Expected names"):
            validate_dataset(self.data)

    def test_prepared_image_lists_ignore_unselected_cached_images(self):
        for split in ("train", "val"):
            image = next((self.root / "images" / split).glob("*.jpg"))
            (self.root / f"{split}.txt").write_text(str(image.resolve()) + "\n", encoding="utf-8")
            self.config[split] = f"{split}.txt"
        # This old cached image has no labels and must never enter this run.
        (self.root / "images" / "train" / "stale.jpg").write_bytes(b"fixture")
        self.write_config()
        result = validate_dataset(self.data)
        self.assertEqual(result["train"]["images"], 1)

    def test_duplicate_image_id_across_splits(self):
        old = self.root / "images" / "val" / "000000000002.jpg"
        old.rename(old.with_name("000000000001.jpg"))
        labels = self.root / "labels" / "val"
        (labels / "000000000002.txt").rename(labels / "000000000001.txt")
        with self.assertRaisesRegex(ValueError, "filenames overlap"):
            validate_dataset(self.data)

    def test_nonfinite_and_outside_boxes_are_rejected(self):
        label = self.root / "labels" / "train" / "000000000001.txt"
        for invalid in ("0 nan 0.5 0.2 0.2\n", "0 0.9 0.5 0.4 0.2\n", "80 0.5 0.5 0.2 0.2\n"):
            with self.subTest(invalid=invalid):
                label.write_text(invalid)
                with self.assertRaisesRegex(ValueError, "Invalid YOLO box"):
                    validate_dataset(self.data)


if __name__ == "__main__":
    unittest.main()
