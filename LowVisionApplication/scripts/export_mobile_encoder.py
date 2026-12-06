"""Build-time only: export the team's MobileCLIP2-S0/dfndr2b image encoder.

No Python or downloads are used by the app. Run in an environment with
open_clip_torch==3.3.0, torch, torchvision, onnx and onnxruntime.
"""
import hashlib
import json
from pathlib import Path
import argparse
import importlib.metadata
import numpy as np
import onnx
import onnxruntime as ort
import torch
import open_clip
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'ios/BlindNavigator/Resources')
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
model, _, transform = open_clip.create_model_and_transforms('MobileCLIP2-S0', pretrained='dfndr2b')
model = model.cpu().eval()
# Fail closed if the team's preprocessing contract changes.
config = open_clip.get_model_preprocess_cfg(model)
assert tuple(config['mean']) == (0., 0., 0.) and tuple(config['std']) == (1., 1., 1.), config
assert config['interpolation'] == 'bilinear' and config['resize_mode'] == 'shortest', config
assert config['size'] in (256, (256, 256)), config

class Encoder(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.visual = source.visual
    def forward(self, images):
        return torch.nn.functional.normalize(self.visual(images).float(), dim=-1)

encoder = Encoder(model).eval()
path = args.output / 'personal_encoder.onnx'
probe = torch.rand(1, 3, 256, 256)
with torch.no_grad():
    torch.onnx.export(encoder, probe, str(path), input_names=['images'], output_names=['embedding'],
                      opset_version=18, dynamo=False)
export = onnx.load(str(path))
# IR 10 supports the operators used here and the supported mobile runtimes.
export.ir_version = 10
onnx.checker.check_model(export)
onnx.save(export, str(path))
session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
rng = np.random.default_rng(42)
images = [Image.new('RGB', (300, 180), (120, 110, 100)),
          Image.fromarray(rng.integers(0, 256, (333, 197, 3), dtype=np.uint8))]
sample = Path(__file__).resolve().parents[2] / 'perception/assets/original.png'
images.append(Image.open(sample).convert('RGB'))
errors = []
for im in images:
    batch = transform(im).unsqueeze(0)
    with torch.no_grad():
        expected = encoder(batch).numpy()
    actual = session.run(None, {'images': batch.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
    errors.append(float(np.max(np.abs(actual-expected))))
# Fixture exercises native crop/resize/channel handling and the real model together.
fixture = images[-1]
fixture.save(args.output / 'encoder_fixture.png')
vector = session.run(None, {'images': transform(fixture).unsqueeze(0).numpy()})[0].reshape(-1)
(args.output / 'encoder_fixture.txt').write_text('\n'.join(map(str, vector.tolist())))
manifest = {'model': 'mobileclip2-s0', 'checkpoint': 'dfndr2b', 'input': [1,3,256,256],
            'output': list(session.get_outputs()[0].shape), 'preprocessing': config,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'parity_max_abs_errors': errors,
            'versions': {k: importlib.metadata.version(k) for k in ['torch','torchvision','open_clip_torch','onnx','onnxruntime']}}
(args.output / 'personal_encoder.manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
