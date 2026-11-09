"""Offline checks for the documented crop workflow and persistence boundary."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from ml.demo import main as demo_main
from ml.images import blank_background
from ml.item_store import ItemStore
from ml.personal_identifier import PersonalIdentifier


class ColorEncoder:
    """Distinguishes solid colors so these checks need no downloaded weights."""

    def __init__(self, *args, **kwargs):
        self.calls = 0

    def embed(self, images, **kwargs):
        self.calls += 1
        vectors = np.stack([np.asarray(im, dtype=np.float32).mean((0, 1)) for im in images])
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = str(Path(self.directory.name) / "items.db")
        self.red = Image.new("RGB", (32, 32), "red")
        self.blue = Image.new("RGB", (32, 32), "blue")

    def identifier(self):
        with patch("ml.personal_identifier.Embedder", ColorEncoder):
            identifier = PersonalIdentifier(self.db, embedder="test", device="cpu")
        self.addCleanup(identifier.store.con.close)
        return identifier

    def test_enrollment_survives_reload_and_preserves_candidate_order(self):
        identifier = self.identifier()
        identifier.enroll("mug", [self.red], category="cup", threshold=0.9, real_size_cm=9.5)
        reloaded = self.identifier()
        result = reloaded.identify("mug", [self.blue, self.red])
        self.assertEqual(result["index"], 1)
        self.assertAlmostEqual(result["score"], 1.0)
        self.assertEqual(result["real_size_cm"], 9.5)
        self.assertEqual(reloaded.category_for("mug"), "cup")

    def test_absent_and_empty_candidates_are_rejected(self):
        identifier = self.identifier()
        identifier.enroll("mug", [self.red], threshold=0.9)
        self.assertIsNone(identifier.identify("mug", [self.blue])["index"])
        self.assertIsNone(identifier.identify("mug", [])["index"])

    def test_track_ids_reuse_embeddings(self):
        identifier = self.identifier()
        identifier.enroll("mug", [self.red])
        identifier.identify("mug", [self.red], track_ids=[10])
        calls = identifier.embedder.calls
        identifier.identify("mug", [self.red], track_ids=[10])
        self.assertEqual(identifier.embedder.calls, calls)

    def test_store_refuses_a_different_encoder(self):
        identifier = self.identifier()
        identifier.enroll("mug", [self.red])
        other = ItemStore(self.db, model_version="different")
        self.addCleanup(other.con.close)
        with self.assertRaisesRegex(ValueError, "re-enrol"):
            other.get("mug")

    def test_confirmation_guard_rejects_different_item(self):
        identifier = self.identifier()
        identifier.enroll("mug", [self.red])
        self.assertTrue(identifier.confirm("mug", self.red))
        self.assertFalse(identifier.confirm("mug", self.blue))
        self.assertEqual(len(identifier.store.get("mug").stored), 2)

    def test_mask_removes_background_and_retains_the_item(self):
        image = Image.new("RGB", (64, 64), "blue")
        ImageDraw.Draw(image).rectangle((16, 16, 48, 48), fill="red")
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).rectangle((16, 16, 48, 48), fill=255)
        masked = blank_background(image, mask)
        self.assertEqual(masked.size, image.size)
        self.assertEqual(masked.getpixel((0, 0)), (124, 124, 124))
        self.assertEqual(masked.getpixel((32, 32)), (255, 0, 0))

    def test_documented_cli_enroll_then_identify(self):
        red_path = Path(self.directory.name) / "red.jpg"
        blue_path = Path(self.directory.name) / "blue.jpg"
        self.red.save(red_path)
        self.blue.save(blue_path)
        common = ["demo", "--db", self.db, "--embedder", "test", "--device", "cpu"]
        with patch("ml.personal_identifier.Embedder", ColorEncoder):
            with patch("sys.argv", common + ["enroll", "mug", "--photos", str(red_path)]):
                with redirect_stdout(StringIO()):
                    demo_main()
            with patch("sys.argv", common + ["identify", "mug", "--candidates", str(blue_path), str(red_path)]):
                output = StringIO()
                with redirect_stdout(output):
                    demo_main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["file"], str(red_path))
        self.assertEqual(result["index"], 1)


if __name__ == "__main__":
    unittest.main()
