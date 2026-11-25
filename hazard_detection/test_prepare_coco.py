"""Focused offline checks for selection, conversion, archive safety and reruns."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image
import yaml

from hazard_detection.prepare_coco import (CLASS_SPECS, NAMES, normalize_box,
                                           prepare, read_metadata, select_split)


def fixture(offset: int = 0) -> dict:
    images, annotations = [], []
    for index, (category_id, _) in enumerate(CLASS_SPECS):
        for repetition in range(3):
            image_id = offset + index * 10 + repetition + 1
            images.append({"id": image_id, "file_name": f"{image_id:012}.jpg",
                           "width": 100, "height": 80, "license": 1})
            annotations.append({"id": image_id * 10, "image_id": image_id,
                                "category_id": category_id, "iscrowd": 0,
                                "bbox": [10, 20, 30, 40]})
    return {"images": images, "annotations": annotations,
            "categories": [{"id": source_id, "name": name} for source_id, name in CLASS_SPECS],
            "licenses": [{"id": 1, "name": "fixture license", "url": "https://example.com/license"}]}


class PreparationTests(unittest.TestCase):
    def test_box_conversion_clipping_and_invalid_values(self):
        self.assertEqual(normalize_box([-10, 20, 40, 40], 100, 80), [0.15, 0.5, 0.3, 0.5])
        for bbox in ([0, 0, -1, 5], [100, 0, 5, 5], [0, 0, float("nan"), 5]):
            with self.assertRaises(ValueError):
                normalize_box(bbox, 100, 80)

    def test_deterministic_selection_and_all_instances(self):
        metadata = fixture()
        # Add a second target instance to every image: selecting an anchor must
        # retain boxes from other target classes too.
        for image in metadata["images"]:
            metadata["annotations"].append({"id": image["id"] * 10 + 1,
                                             "image_id": image["id"], "category_id": 62,
                                             "iscrowd": 0, "bbox": [50, 10, 10, 10]})
        first = select_split(metadata, "train2017", 2, 7)
        self.assertEqual(first, select_split(copy.deepcopy(metadata), "train2017", 2, 7))
        self.assertLessEqual(first["image_count"], 10)
        self.assertTrue(all(len(sample["annotations"]) == 2 for sample in first["samples"]))
        self.assertTrue(all(len(ids) == 2 for ids in first["anchor_image_ids"].values()))

    def test_crowd_image_exclusion_and_class_mapping(self):
        metadata = fixture()
        metadata["annotations"].append({"id": 9999, "image_id": 1,
                                         "category_id": 62, "iscrowd": 1, "bbox": [0, 0, 50, 50]})
        result = select_split(metadata, "train2017", 2, 42)
        self.assertNotIn(1, [sample["image_id"] for sample in result["samples"]])
        self.assertEqual(result["excluded_target_crowd_image_count"], 1)
        mapping = {source_id: index for index, (source_id, _) in enumerate(CLASS_SPECS)}
        for sample in result["samples"]:
            for annotation in sample["annotations"]:
                self.assertEqual(annotation["class_id"], mapping[annotation["coco_category_id"]])

    def test_insufficient_class_and_unsafe_filename_fail(self):
        with self.assertRaisesRegex(ValueError, "eligible"):
            select_split(fixture(), "train2017", 4, 42)
        metadata = fixture()
        for image in metadata["images"]:
            image["file_name"] = "../outside.jpg"
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            select_split(metadata, "train2017", 1, 42)

    def test_archive_members_are_read_without_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "source.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("annotations/instances_train2017.json", json.dumps(fixture()))
                zipped.writestr("../outside.txt", "must never be extracted")
            self.assertEqual(read_metadata(archive, "train2017"), fixture())
            self.assertEqual(list(root.iterdir()), [archive])
            self.assertFalse((root.parent / "outside.txt").exists())

    def test_prepare_rerun_uses_explicit_lists_and_native_splits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "source" / "annotations_trainval2017.zip"
            archive.parent.mkdir(parents=True)
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("annotations/instances_train2017.json", json.dumps(fixture()))
                zipped.writestr("annotations/instances_val2017.json", json.dumps(fixture(1000)))

            def fake_download(url: str, target: Path):
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (100, 80)).save(target)

            with patch("hazard_detection.prepare_coco.download", side_effect=fake_download) as downloader:
                first = prepare(root, 2, 1, 42, workers=1)
                self.assertGreater(downloader.call_count, 0)
                downloader.reset_mock()
                second = prepare(root, 1, 1, 42, workers=1)
                downloader.assert_not_called()
            train_ids = {sample["image_id"] for sample in second["splits"]["train2017"]["samples"]}
            val_ids = {sample["image_id"] for sample in second["splits"]["val2017"]["samples"]}
            self.assertFalse(train_ids & val_ids)
            self.assertLess(second["splits"]["train2017"]["image_count"],
                            first["splits"]["train2017"]["image_count"])
            self.assertEqual(len((root / "train.txt").read_text().splitlines()), len(train_ids))
            configuration = yaml.safe_load((root / "data.yaml").read_text())
            self.assertEqual(configuration["path"], str(root.resolve()))
            self.assertEqual(configuration["names"], NAMES)


if __name__ == "__main__":
    unittest.main()
