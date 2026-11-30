"""Validate deployment provenance and install a supplied model without changing originals."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
# Reuse the team's contract/manifest rules, including explicitly supported legacy exports.
sys.path.insert(0, str(ROOT/'perception/model-prep'))
from inspect_onnx import validate_manifest


def deployment_manifest(model):
    model = Path(model).resolve()
    manifest = model.with_suffix('.manifest.json')
    validate_manifest(model, manifest, allow_legacy=True)
    return json.loads(manifest.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    data = deployment_manifest(args.model)
    destination = ROOT/'perception/models'/args.model.name
    destination.parent.mkdir(exist_ok=True)
    for source, output in [(args.model, destination),
                           (args.model.with_suffix('.manifest.json'), destination.with_suffix('.manifest.json'))]:
        if source.resolve() == output.resolve():
            continue
        if output.exists() and source.read_bytes() != output.read_bytes():
            raise ValueError(f'Refusing to replace a different installed file: {output}')
    for source, output in [(args.model, destination),
                           (args.model.with_suffix('.manifest.json'), destination.with_suffix('.manifest.json'))]:
        if source.resolve() != output.resolve():
            shutil.copy2(source, output)
    print(f'Installed {len(data["classes"])}-class detector: {destination}')
    print('Classes: '+', '.join(data['classes']))
    print('SHA-256: '+hashlib.sha256(destination.read_bytes()).hexdigest())

if __name__ == '__main__': main()
