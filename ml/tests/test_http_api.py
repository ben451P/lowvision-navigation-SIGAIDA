"""HTTP contract tests with a deterministic encoder and real SQLite persistence."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from PIL import Image

try:
    from fastapi.testclient import TestClient
    from ml.http_api import Settings, create_app
except ModuleNotFoundError as error:
    if error.name in {"fastapi", "httpx", "pydantic", "multipart"}:
        raise unittest.SkipTest("Install ml/requirements-api.txt to run the HTTP tests.") from error
    raise

from ml.personal_identifier import PersonalIdentifier
from ml.tests.test_recognition import ColorEncoder


def png(color="red", size=(32, 32), mode="RGB"):
    output = BytesIO()
    Image.new(mode, size, color).save(output, format="PNG")
    return output.getvalue()


def upload(field="crops", color="red", **kwargs):
    return field, ("image.png", png(color, **kwargs), "image/png")


class HttpApiTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.config = Settings(db_path=str(Path(temporary.name) / "items.db"),
                               embedder="test", device="cpu")
        self.created = []
        self.encoder_threads = set()
        owner = self

        class RecordingEncoder(ColorEncoder):
            def embed(self, images, **kwargs):
                owner.encoder_threads.add(threading.get_ident())
                return super().embed(images, **kwargs)

        def factory(*args, **kwargs):
            with patch("ml.personal_identifier.Embedder", RecordingEncoder):
                identifier = PersonalIdentifier(*args, **kwargs)
            self.created.append(identifier)
            return identifier

        self.factory = factory
        self.client = self.open_client(self.config)

    def open_client(self, config):
        client = TestClient(create_app(config, identifier_factory=self.factory))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def enroll(self, label="mug", **fields):
        response = self.client.post("/items", data={"label": label, "threshold": "0.9", **fields},
                                    files=[upload()])
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_startup_health_and_interactive_contract(self):
        self.assertEqual(self.client.get("/health").json(),
                         {"status": "ready", "embedder": "test", "device": "cpu"})
        self.assertEqual(self.client.get("/docs").status_code, 200)
        schema = self.client.get("/openapi.json").json()
        self.assertIn("/items/{label}/identify", schema["paths"])
        self.assertEqual(self.client.get("/items").json(), [])
        self.assertEqual(len(self.created), 1)

    def test_enrollment_and_ordered_identification(self):
        item = self.enroll(category="cup", real_size_cm="9.5")
        self.assertEqual(item["category"], "cup")
        self.assertEqual(item["example_count"], 1)
        response = self.client.post("/items/mug/identify", files=[upload(color="blue"), upload()])
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["index"], 1)
        self.assertEqual(result["label"], "mug")
        self.assertEqual(result["real_size_cm"], 9.5)
        self.assertAlmostEqual(result["score"], 1.0)
        self.assertEqual(len(result["scores"]), 2)
        self.assertEqual(self.client.get("/items/mug").json(), item)
        self.assertEqual(self.client.get("/items").json(), [item])
        self.assertEqual(len(self.created), 1)

    def test_rejection_and_empty_detection_batches(self):
        self.enroll()
        absent = self.client.post("/items/mug/identify", files=[upload(color="blue")])
        self.assertIsNone(absent.json()["index"])
        empty = self.client.post("/items/mug/identify")
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertIsNone(empty.json()["index"])
        self.assertEqual(empty.json()["scores"], [])

    def test_masks_match_their_crop_and_are_accepted(self):
        files = [upload(), upload("masks", 255, mode="L")]
        response = self.client.post("/items", data={"label": "mug"}, files=files)
        self.assertEqual(response.status_code, 201, response.text)
        response = self.client.post("/items/mug/identify", files=files)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["index"], 0)

    def test_invalid_masks_are_rejected(self):
        self.enroll()
        for files in [
            [upload(), upload(), upload("masks", 255, mode="L")],
            [upload(), upload("masks", 255, size=(10, 10), mode="L")],
        ]:
            with self.subTest(files=len(files)):
                response = self.client.post("/items/mug/identify", files=files)
                self.assertEqual(response.status_code, 422, response.text)

    def test_bad_image_and_unsupported_image_format(self):
        response = self.client.post("/items", data={"label": "mug"},
                                    files=[("crops", ("bad.png", b"not a picture", "image/png"))])
        self.assertEqual(response.status_code, 400)
        output = BytesIO()
        Image.new("RGB", (32, 32), "red").save(output, format="GIF")
        response = self.client.post("/items", data={"label": "mug"},
                                    files=[("crops", ("bad.gif", output.getvalue(), "image/gif"))])
        self.assertEqual(response.status_code, 415)
        self.assertEqual(self.client.get("/items").json(), [])

    def test_counts_file_bytes_batch_bytes_and_pixels_are_limited(self):
        cases = [
            (replace(self.config, max_crops=1), [upload(), upload()]),
            (replace(self.config, max_file_bytes=2), [upload()]),
            (replace(self.config, max_batch_bytes=2), [upload()]),
            (replace(self.config, max_image_pixels=16), [upload()]),
        ]
        for config, files in cases:
            with self.subTest(config=config):
                client = self.open_client(config)
                response = client.post("/items", data={"label": "mug"}, files=files)
                self.assertEqual(response.status_code, 413, response.text)

    def test_missing_items_and_duplicate_enrollment(self):
        self.assertEqual(self.client.get("/items/missing").status_code, 404)
        self.assertEqual(self.client.post("/items/missing/identify").status_code, 404)
        self.assertEqual(self.client.delete("/items/missing").status_code, 404)
        original = self.enroll()
        duplicate = self.client.post("/items", data={"label": "mug"}, files=[upload(color="blue")])
        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(self.client.get("/items/mug").json(), original)

    def test_replacement_and_delete_do_not_leave_orphaned_vectors(self):
        original = self.enroll()
        response = self.client.put("/items/mug", data={"threshold": "0.9"},
                                   files=[upload(color="blue"), upload(color="blue")])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["item_id"], original["item_id"])
        self.assertEqual(response.json()["example_count"], 2)
        with closing(sqlite3.connect(self.config.db_path)) as database:
            self.assertEqual(database.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0], 2)
        self.assertEqual(self.client.delete("/items/mug").status_code, 204)
        self.assertEqual(self.client.get("/items").json(), [])
        with closing(sqlite3.connect(self.config.db_path)) as database:
            self.assertEqual(database.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0], 0)

    def test_failed_replacement_preserves_existing_item(self):
        original = self.enroll()
        response = self.client.put("/items/mug", files=[("crops", ("bad.png", b"bad", "image/png"))])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.get("/items/mug").json(), original)

    def test_confirmation_keeps_the_similarity_guard(self):
        self.enroll()
        response = self.client.post("/items/mug/confirm", files=[upload("crop", "blue")])
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["added"])
        response = self.client.post("/items/mug/confirm", files=[upload("crop")])
        self.assertTrue(response.json()["added"])
        self.assertEqual(response.json()["example_count"], 2)

    def test_validation_and_zero_threshold(self):
        for fields in [{"label": " "}, {"label": "bad/name"}, {"threshold": "1.5"},
                       {"threshold": "nan"}, {"real_size_cm": "0"}, {"real_size_cm": "inf"}]:
            with self.subTest(fields=fields):
                response = self.client.post("/items", data={"label": "mug", **fields}, files=[upload()])
                self.assertEqual(response.status_code, 422, response.text)
        item = self.enroll(threshold="0")
        self.assertEqual(item["threshold"], 0)

    def test_persistence_and_encoder_mismatch_after_restart(self):
        self.enroll()
        with TestClient(create_app(self.config, identifier_factory=self.factory)) as client:
            result = client.post("/items/mug/identify", files=[upload()])
            self.assertEqual(result.json()["index"], 0)
        changed = replace(self.config, embedder="different")
        with TestClient(create_app(changed, identifier_factory=self.factory)) as client:
            self.assertEqual(client.post("/items/mug/identify", files=[upload()]).status_code, 409)
            response = client.put("/items/mug", files=[upload()])
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["model_version"], "different")

    def test_concurrent_requests_use_one_model_and_owning_database_thread(self):
        self.enroll()
        def identify(_):
            return self.client.post("/items/mug/identify", files=[upload()])
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(identify, range(8)))
        self.assertTrue(all(r.status_code == 200 and r.json()["index"] == 0 for r in responses))
        self.assertEqual(len(self.created), 1)
        self.assertEqual(len(self.encoder_threads), 1)
        self.assertNotIn(threading.get_ident(), self.encoder_threads)


if __name__ == "__main__":
    unittest.main()
