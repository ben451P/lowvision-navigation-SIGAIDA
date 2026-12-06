"""Validate and stage a detector+manifest without regenerating signing settings.

Usage: python stage_detector.py perception/build/model-23-ipad/yoloe-26n-seg.onnx
Requires the model-prep Python environment. Keeps the previous model under build/.
"""
from pathlib import Path
import argparse
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from integration.model_assets import deployment_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    model = args.model.resolve()
    metadata = deployment_manifest(model)
    resources = ROOT / 'LowVisionApplication/ios/BlindNavigator/Resources'
    destination = resources / 'yoloe-26n-seg.onnx'
    if model == destination.resolve():
        print('Bundled detector already validated.')
        return
    if destination.exists():
        previous = deployment_manifest(destination)
        digest = previous['artifacts'][destination.name]
        backup = ROOT / 'perception/build/detector-backups' / digest
        backup.mkdir(parents=True, exist_ok=True)
        shutil.copy2(destination, backup / destination.name)
        shutil.copy2(destination.with_suffix('.manifest.json'), backup / destination.with_suffix('.manifest.json').name)
    resources.mkdir(parents=True, exist_ok=True)
    for source, target in [(model, destination), (model.with_suffix('.manifest.json'), destination.with_suffix('.manifest.json'))]:
        temporary = target.with_suffix(target.suffix + '.staging')
        shutil.copy2(source, temporary)
        temporary.replace(target)
    deployment_manifest(destination)
    print(f'Staged {len(metadata["classes"])} classes: {destination}')


if __name__ == '__main__':
    main()
