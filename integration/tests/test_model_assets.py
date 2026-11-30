import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from integration.model_assets import deployment_manifest
from model_config import CLASSES, EXPORT_SETTINGS, TEXT_PROMPTS, ULTRALYTICS_VERSION

class AssetTests(unittest.TestCase):
    def test_known_profiles_and_tampering(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)/'yoloe-26n-seg.onnx'
            model.write_bytes(b'manifest-unit-fixture')
            sidecar = model.with_suffix('.manifest.json')
            for count, vocab in [(15,'sigaida_vocab.npz'),(23,'sigaida_vocab_v3.npz')]:
                manifest=dict(classes=list(CLASSES[:count]), export_settings=EXPORT_SETTINGS,
                              versions={'ultralytics':ULTRALYTICS_VERSION},
                              artifacts={model.name:hashlib.sha256(model.read_bytes()).hexdigest(),
                                         'yoloe-26n-seg.pt':'0'*64,vocab:'1'*64})
                if count == 23: manifest['text_prompts'] = list(TEXT_PROMPTS)
                sidecar.write_text(json.dumps(manifest))
                self.assertEqual(len(deployment_manifest(model)['classes']),count)
                for key in ['hash','labels','settings']:
                    bad=copy.deepcopy(manifest)
                    if key == 'hash': bad['artifacts'][model.name]='a'*64
                    if key == 'labels': bad['classes'].reverse()
                    if key == 'settings': bad['export_settings']['dynamic']=True
                    sidecar.write_text(json.dumps(bad))
                    with self.assertRaises(ValueError): deployment_manifest(model)
