"""Focused checks; run with python -B -m unittest discover -s perception/model-prep."""

# Used to check the project's own Python functions and scripts

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parent


class ModelPrepTests(unittest.TestCase):
    def test_imports_do_not_load_models_or_require_ml_packages(self):
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-c",
             "import prepare_yoloe, export_yoloe, inspect_onnx, compare_inference"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_old_six_class_vocabulary_is_rejected(self):
        config = importlib.import_module("model_config")
        old_names = ["person", "chair", "table", "door", "towel", "backpack"]
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            config.validate_classes(old_names)
        config.validate_classes(dict(enumerate(config.CLASSES)))
        with self.assertRaises(ValueError):
            config.validate_classes(list(reversed(config.CLASSES)))

    def test_missing_checkpoint_is_checked_even_with_optimized_python(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-O", str(ROOT / "prepare_yoloe.py"),
                 "--models-dir", directory],
                capture_output=True, text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing checkpoint", result.stderr)

    def test_contract_rejects_wrong_labels_shapes_dtype_and_prediction_mode(self):
        config = importlib.import_module("model_config")
        inspect = importlib.import_module("inspect_onnx")
        inputs = [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])]
        outputs = [
            helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 300, 38]),
            helper.make_tensor_value_info("output1", TensorProto.FLOAT, [1, 32, 160, 160]),
        ]
        nodes, initializers = [], []
        for output, shape in zip(outputs, ([1, 300, 38], [1, 32, 160, 160])):
            name = output.name + "_shape"
            initializers.append(helper.make_tensor(name, TensorProto.INT64, [len(shape)], shape))
            nodes.append(helper.make_node("ConstantOfShape", [name], [output.name]))
        model = helper.make_model(
            helper.make_graph(nodes, "contract", inputs, outputs, initializer=initializers),
            opset_imports=[helper.make_opsetid("", 18)], ir_version=8,
        )
        helper.set_model_props(model, {
            "names": str(dict(enumerate(config.CLASSES))), "task": "segment",
            "version": "8.4.189", "end2end": "True",
            "args": "{'nms': False, 'dynamic': False, 'batch': 1}",
        })
        inspect.validate_contract(model)
        bad = onnx.ModelProto()
        for field in ("labels", "shape", "dtype", "nms", "opset"):
            with self.subTest(field=field):
                bad.CopyFrom(model)
                if field == "labels":
                    next(p for p in bad.metadata_props if p.key == "names").value = "{0: 'person'}"
                elif field == "shape":
                    bad.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 320
                elif field == "dtype":
                    bad.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT16
                elif field == "nms":
                    next(p for p in bad.metadata_props if p.key == "args").value = "{'nms': True}"
                else:
                    bad.opset_import[0].version = 19
                with self.assertRaises(ValueError):
                    inspect.validate_contract(bad)

    def test_manifest_detects_replaced_model_and_vocabulary(self):
        config = importlib.import_module("model_config")
        export = importlib.import_module("export_yoloe")
        inspect = importlib.import_module("inspect_onnx")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, vocab, output = (root / name for name in (
                config.CHECKPOINT_NAME, config.VOCAB_NAME, config.ONNX_NAME))
            for path in (checkpoint, vocab, output):
                path.write_bytes(path.suffix.encode())
            manifest = export.write_manifest(output, checkpoint, vocab)
            inspect.validate_manifest(output, manifest)
            data = json.loads(manifest.read_text())
            self.assertEqual(data["classes"][14], "elevator")
            self.assertEqual(data["classes"][16], "phone")
            self.assertEqual(data["text_prompts"][16], "cell phone")
            old_prompts = {**data, "text_prompts": data["classes"]}
            manifest.write_text(json.dumps(old_prompts))
            with self.assertRaisesRegex(ValueError, "text prompts"):
                inspect.validate_manifest(output, manifest)
            manifest.write_text(json.dumps(data))
            vocab.write_bytes(b"different vocabulary")
            with self.assertRaisesRegex(ValueError, "hash"):
                inspect.validate_manifest(output, manifest)
            vocab.write_bytes(b".npz")
            output.write_bytes(b"different model")
            with self.assertRaisesRegex(ValueError, "hash"):
                inspect.validate_manifest(output, manifest)

    def test_manifest_requires_all_source_hashes_and_valid_containers(self):
        config = importlib.import_module("model_config")
        export = importlib.import_module("export_yoloe")
        inspect = importlib.import_module("inspect_onnx")
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in (
                config.ONNX_NAME, config.CHECKPOINT_NAME, config.VOCAB_NAME)]
            for path in paths:
                path.write_bytes(b"fixture")
            output, checkpoint, vocab = paths
            manifest = export.write_manifest(output, checkpoint, vocab)
            original = json.loads(manifest.read_text())
            missing_hash = json.loads(manifest.read_text())
            del missing_hash["artifacts"][vocab.name]
            for data in ([], {**original, "artifacts": []}, missing_hash):
                with self.subTest(data=data):
                    manifest.write_text(json.dumps(data))
                    with self.assertRaises(ValueError):
                        inspect.validate_manifest(output, manifest)

    def test_reference_keeps_confident_detections_with_empty_masks(self):
        compare = importlib.import_module("compare_inference")
        import numpy as np
        import torch
        from ultralytics.models.yolo.segment.predict import SegmentationPredictor

        # A narrow characterization of the real predictor: the second row has a zero mask.
        predictions = torch.zeros((2, 38))
        predictions[:, :6] = torch.tensor([[10, 10, 100, 100, 0.9, 0],
                                           [200, 200, 300, 300, 0.8, 0]])
        predictions[0, 6] = 1
        prototypes = torch.ones((32, 160, 160))
        image = np.zeros((640, 640, 3), dtype=np.uint8)

        class SyntheticModel:
            def predict(self, tensor, **kwargs):
                predictor_type = kwargs.get("predictor", SegmentationPredictor)
                predictor = predictor_type.__new__(predictor_type)
                predictor.model = SimpleNamespace(names={0: "person"})
                predictor.args = SimpleNamespace(retina_masks=False)
                params = [predictions.clone(), tensor, image, "fixture.png"]
                if issubclass(predictor_type, SegmentationPredictor):
                    params.append(prototypes)
                return [predictor.construct_result(*params)]

        tensor = np.zeros((1, 3, 640, 640))
        # Verify the upstream behavior that originally made comparison asymmetric.
        self.assertEqual(len(SyntheticModel().predict(tensor)[0].boxes), 1)
        actual = compare.reference_detections(SyntheticModel(), tensor)
        self.assertEqual(actual.shape, (2, 6))


if __name__ == "__main__":
    unittest.main()
