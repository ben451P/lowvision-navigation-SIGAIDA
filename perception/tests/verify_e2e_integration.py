"""Parts 3/4: retain Python references and compare native NMS-free detections."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from onnx_reference import decode, inspect_model, run_reference


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def compare(expected, actual):
    require(len(expected) == len(actual), 'Detection count differs for identical input pixels')
    remaining = list(actual)
    score_error, box_error = 0.0, 0.0
    for reference in expected:
        candidates = [(i, float(np.max(np.abs(np.array(d['box_xyxy']) - reference['box_xyxy']))))
                      for i, d in enumerate(remaining) if d['class_id'] == reference['class_id']]
        require(bool(candidates), 'Missing class in native results')
        index, error = min(candidates, key=lambda value: value[1])
        native = remaining.pop(index)
        delta = abs(reference['confidence'] - native['confidence'])
        require(error <= 1.01, f'Box difference {error} pixels exceeds integer rounding tolerance')
        require(delta <= 0.0001, f'Score difference {delta} exceeds tolerance')
        box_error, score_error = max(box_error, error), max(score_error, delta)
    return dict(max_box_error_pixels=box_error, max_score_error=score_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--images', required=True, nargs='+', type=Path)
    parser.add_argument('--output', default=Path('results/e2e-validation'), type=Path)
    parser.add_argument('--confidence', default=.25, type=float)
    parser.add_argument('--require-label', help='Expected correct label in the first photo')
    parser.add_argument('--provenance', default='Provided model file; origin not independently verified')
    args = parser.parse_args()
    session, metadata = inspect_model(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-'), dir=args.output))
    first = cv2.imread(str(args.images[0]))
    require(first is not None and first.shape[1] >= 5, 'First fixture must be a readable photo at least 5 pixels wide')
    fixtures = run / 'fixtures'
    fixtures.mkdir()
    cv2.imwrite(str(fixtures / 'odd-resize.png'), cv2.resize(first, (911, 681)))
    margin = first.shape[1] // 5
    cv2.imwrite(str(fixtures / 'portrait-crop.png'), first[:, margin:first.shape[1] - margin])
    cv2.imwrite(str(fixtures / 'blank.png'), np.zeros((321, 517, 3), np.uint8))
    photos = args.images + [fixtures / name for name in ('odd-resize.png', 'portrait-crop.png', 'blank.png')]
    summary = dict(model_sha256=metadata['model_sha256'], provenance=args.provenance, cases=[])
    summary_path = run / 'comparison.json'
    summary['status'] = 'running'
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    for index, photo in enumerate(photos):
        case = run / f'{index:02d}-{photo.stem}'
        ref = run_reference(session, metadata, photo, case / 'python', args.confidence)
        native_dir = case / 'cpp'
        native_dir.mkdir()
        process = subprocess.run([str(args.binary.resolve()), str(args.model.resolve()), str(photo.resolve()),
                                  str(native_dir / 'annotated.jpg'), '--json', str(native_dir / 'detections.json'),
                                  '--confidence', str(args.confidence)], capture_output=True, text=True)
        (native_dir / 'runtime.log').write_text(process.stdout + process.stderr)
        require(process.returncode == 0, process.stderr[-2000:])
        actual = json.loads((native_dir / 'detections.json').read_text())
        require(actual['prompts'] == ref['prompts'], 'Native class mapping differs')
        require(actual['nms_applied'] is False and actual['iou_threshold'] is None, 'Unexpected NMS')
        actual.update(model_sha256=ref['model_sha256'], input_sha256=ref['input_sha256'])
        (native_dir / 'detections.json').write_text(json.dumps(actual, indent=2) + '\n')
        fixture_binary = args.binary.with_name('verify_yoloe_decode' + args.binary.suffix)
        tensor_file = native_dir / 'input.f32'
        process = subprocess.run([str(fixture_binary.resolve()), str(photo.resolve()), str(tensor_file), '640'],
                                 capture_output=True, text=True)
        require(process.returncode == 0, process.stderr[-2000:])
        native_input = np.fromfile(tensor_file, np.float32).reshape(1, 3, 640, 640)
        python_input = np.load(case / 'python/input.npy', allow_pickle=False)
        pixel_error = float(np.max(np.abs(native_input - python_input)))
        require(pixel_error <= 1 / 255 + 1e-6, 'Image preprocessing differs by more than one uint8 level')
        same_input_raw = session.run(['output0'], {'images': native_input})[0]
        np.save(native_dir / 'python_same_input_output0.npy', same_input_raw)
        expected = decode(same_input_raw, ref['geometry'], args.confidence)
        comparison = compare(expected, actual['detections'])
        comparison.update(photo=photo.name, python_count=ref['detection_count'],
                          cpp_count=actual['detection_count'], max_input_difference=pixel_error)
        if index == 0 and args.require_label:
            require(any(d['label'] == args.require_label for d in actual['detections']),
                    f'Expected {args.require_label} in the first photo')
        if photo == fixtures / 'blank.png':
            require(actual['detection_count'] == 0, 'Unexpected detection on blank fixture')
        summary['cases'].append(comparison)
        summary_path.write_text(json.dumps(summary, indent=2) + '\n')
        print('PASS', photo.name, comparison)
    # Verify class-order mistakes and unsupported metadata cannot silently mislabel objects.
    with tempfile.TemporaryDirectory(prefix='e2e-bad-metadata-') as temp:
        graph = onnx.load(str(args.model))
        base_metadata = {v.key: v.value for v in graph.metadata_props}
        for change in ({'names': "{0: 'chair', 1: 'person'}"}, {'version': 'unknown'}, {'end2end': 'False'}):
            onnx.helper.set_model_props(graph, dict(base_metadata, **change))
            bad = Path(temp) / 'bad.onnx'
            onnx.save(graph, str(bad))
            try:
                inspect_model(bad)
            except ValueError:
                pass
            else:
                raise RuntimeError('Python accepted incompatible model metadata')
            process = subprocess.run([str(args.binary.resolve()), str(bad), str(args.images[0].resolve()),
                                      str(Path(temp) / 'unused.jpg')], capture_output=True, text=True)
            require(process.returncode != 0, 'C++ accepted incompatible model metadata')
        process = subprocess.run([str(args.binary.resolve()), str(args.model.resolve()),
                                  str(args.images[0].resolve()), str(Path(temp) / 'unused.jpg'),
                                  '--iou', '.7'], capture_output=True, text=True)
        require(process.returncode != 0, 'NMS-free path accepted an inapplicable IoU option')
    summary.update(status='passed', metadata_rejection_checks='passed')
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'PASS: permanent references and comparison saved to {run.resolve()}')


if __name__ == '__main__':
    main()
