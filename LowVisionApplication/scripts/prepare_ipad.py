"""Stage verified native dependencies and models for an offline iPad build.

Run export_mobile_encoder.py first. Downloads occur on the build Mac only.
The runtime binaries and model files stay Git-ignored.
"""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
VENDOR = APP / 'ios/Vendor'
RESOURCES = APP / 'ios/BlindNavigator/Resources'
sys.path.insert(0, str(ROOT))
from integration.model_assets import deployment_manifest


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(name, url, checksum):
    cache = VENDOR / 'downloads'
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if not path.exists() or digest(path) != checksum:
        temporary = path.with_suffix('.partial')
        subprocess.run(['curl', '--fail', '--location', '--retry', '3', url, '-o', str(temporary)], check=True)
        if digest(temporary) != checksum:
            temporary.unlink()
            raise ValueError(f'Download checksum mismatch: {name}')
        temporary.replace(path)
    return path


def main():
    RESOURCES.mkdir(parents=True, exist_ok=True)
    # Preserve a validated detector staged explicitly for this app.
    detector = RESOURCES / 'yoloe-26n-seg.onnx'
    if not detector.exists():
        detector = ROOT / 'perception/models/yoloe-26n-seg.onnx'
    manifest = deployment_manifest(detector)
    encoder = RESOURCES / 'personal_encoder.onnx'
    metadata = json.loads((RESOURCES / 'personal_encoder.manifest.json').read_text())
    if (metadata['sha256'] != digest(encoder) or metadata['model'] != 'mobileclip2-s0'
            or metadata['checkpoint'] != 'dfndr2b' or metadata['input'] != [1, 3, 256, 256]):
        raise ValueError('Export and validate the MobileCLIP2-S0 encoder first')
    opencv = download('opencv-4.12.0-ios-framework.zip',
        'https://github.com/opencv/opencv/releases/download/4.12.0/opencv-4.12.0-ios-framework.zip',
        '86b42c9f141cd9169b91be2fc380b0e556a88a95c98ccc8e7aef8349ab74cf70')
    # Official Microsoft NuGet distribution contains the same static iOS XCFramework.
    ort = download('microsoft.ml.onnxruntime.1.30.0.nupkg',
        'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.30.0/microsoft.ml.onnxruntime.1.30.0.nupkg',
        '30df119bd9164eaa187666d93147448fdd4a9a1a3caf83f1505daf7af2d1c5d2')
    if not (VENDOR / 'opencv2.framework').exists():
        subprocess.run(['unzip', '-q', str(opencv), '-d', str(VENDOR)], check=True)
    with zipfile.ZipFile(ort) as archive:
        nested = VENDOR / 'downloads/onnxruntime.xcframework.zip'
        nested.write_bytes(archive.read('runtimes/ios/native/onnxruntime.xcframework.zip'))
        notices = archive.read('LICENSE').decode() + '\n' + archive.read('ThirdPartyNotices.txt').decode()
    if not (VENDOR / 'onnxruntime.xcframework').exists():
        subprocess.run(['unzip', '-q', str(nested), '-d', str(VENDOR)], check=True)
    (VENDOR / 'include').mkdir(exist_ok=True)
    include = VENDOR / 'include/opencv2'
    if not include.exists():
        include.symlink_to('../opencv2.framework/Headers')
    for source in (detector, detector.with_suffix('.manifest.json'),
                   ROOT/'spatial/schema.sql', ROOT/'perception/assets/original.png'):
        if source.resolve() != (RESOURCES / source.name).resolve():
            shutil.copy2(source, RESOURCES / source.name)
    (RESOURCES/'ThirdPartyNotices.txt').write_text(
        'OpenCV 4.12.0: https://github.com/opencv/opencv/blob/4.12.0/LICENSE\n'
        'MobileCLIP2-S0/dfndr2b: https://huggingface.co/apple/MobileCLIP2-S0\n'
        'YOLOE: https://github.com/ultralytics/ultralytics/blob/main/LICENSE\n\n'
        'ONNX Runtime 1.30.0 and bundled third-party notices:\n' + notices)
    subprocess.run([sys.executable, str(APP/'scripts/generate_project.py')], check=True)
    print(f'Ready: {len(manifest["classes"])}-class detector, MobileCLIP2 encoder, native iOS libraries.')


if __name__ == '__main__':
    main()
