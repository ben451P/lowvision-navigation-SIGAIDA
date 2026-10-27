"""Part 3: run the team's NMS-free ONNX export and retain reference artifacts.

Uses ONNX Runtime directly; no PyTorch, checkpoint, vocabulary or re-export needed.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import onnx
import onnxruntime as ort

LABELS = ['person', 'chair', 'table', 'door', 'towel', 'backpack']
CONTRACT = 'sigaida-yoloe26-e2e-seg-v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inspect_model(path):
    path = Path(path).expanduser().resolve()
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    opsets = {item.domain: item.version for item in graph.opset_import}
    if opsets.get('') != 18:
        raise ValueError('Expected the team export with ONNX opset 18.')
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    metadata = session.get_modelmeta().custom_metadata_map
    if (metadata.get('version') != '8.4.189' or metadata.get('task') != 'segment'
            or metadata.get('end2end') != 'True'):
        raise ValueError('Expected Ultralytics 8.4.189, segment, end2end=True metadata.')
    # literal_eval reads a dictionary; it does not execute metadata as Python code.
    names = ast.literal_eval(metadata.get('names', '{}'))
    if names != dict(enumerate(LABELS)):
        raise ValueError('Class IDs must match person,chair,table,door,towel,backpack exactly.')
    inputs, outputs = session.get_inputs(), session.get_outputs()
    expected = [('images', [1, 3, 640, 640]), ('output0', [1, 300, 38]),
                ('output1', [1, 32, 160, 160])]
    actual = inputs + outputs
    if len(inputs) != 1 or len(outputs) != 2 or any(
        item.name != name or item.shape != shape or item.type != 'tensor(float)'
        for item, (name, shape) in zip(actual, expected)
    ):
        raise ValueError('Unexpected tensor names, shapes or data types.')
    report = {'model_filename': path.name, 'model_sha256': sha256(path), 'opsets': opsets,
              'metadata': metadata, 'contract': CONTRACT,
              'tensors': [{'name': v.name, 'shape': v.shape, 'type': v.type} for v in actual]}
    return session, report


def preprocess(image):
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected a readable BGR color image.')
    height, width = image.shape[:2]
    ratio = min(640 / width, 640 / height)
    resized_width, resized_height = max(1, round(width * ratio)), max(1, round(height * ratio))
    left, top = (640 - resized_width) // 2, (640 - resized_height) // 2
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, 640 - resized_height - top,
                               left, 640 - resized_width - left, cv2.BORDER_CONSTANT,
                               value=(114, 114, 114))
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    geometry = dict(width=width, height=height, resized_width=resized_width,
                    resized_height=resized_height, left=left, top=top)
    return tensor, padded, geometry


def decode(raw, geometry, confidence):
    if not np.isfinite(confidence) or not 0 < confidence <= 1:
        raise ValueError('Confidence must be greater than 0 and at most 1.')
    if raw.shape != (1, 300, 38) or raw.dtype != np.float32:
        raise ValueError('Expected float32 output0 [1,300,38].')
    if any(geometry[key] <= 0 for key in ('width', 'height', 'resized_width', 'resized_height')):
        raise ValueError('Invalid image geometry.')
    detections = []
    sx = np.float32(geometry['resized_width']) / np.float32(geometry['width'])
    sy = np.float32(geometry['resized_height']) / np.float32(geometry['height'])
    for row in raw[0]:
        # Ignore 32 mask coefficients. Boxes are xyxy, not center/width/height.
        x1, y1, x2, y2, score, cls = row[:6]
        if not np.isfinite(row[:6]).all() or score <= confidence or score > 1:
            continue
        if cls < 0 or cls >= len(LABELS) or cls != np.floor(cls) or x2 <= x1 or y2 <= y1:
            continue
        box = np.array([x1, y1, x2, y2], dtype=np.float32)
        box[[0, 2]] = np.clip((box[[0, 2]] - geometry['left']) / sx, 0, geometry['width'])
        box[[1, 3]] = np.clip((box[[1, 3]] - geometry['top']) / sy, 0, geometry['height'])
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        detections.append({'class_id': int(cls), 'label': LABELS[int(cls)],
                           'confidence': float(score), 'box_xyxy': box.tolist()})
    # This export is already NMS-free. Preserve its rows; do not apply an extra NMS.
    return detections


def run_reference(session, report, photo, output, confidence=0.25):
    if not np.isfinite(confidence) or not 0 < confidence <= 1:
        raise ValueError('Confidence must be greater than 0 and at most 1.')
    photo = Path(photo).expanduser().resolve()
    image = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    tensor, padded, geometry = preprocess(image)
    start = time.perf_counter()
    raw, prototypes = session.run(None, {'images': tensor})
    elapsed = (time.perf_counter() - start) * 1000
    detections = decode(raw, geometry, confidence)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # Keep the exact input and unfiltered detections, including missed/low-score guesses.
    np.save(output / 'input.npy', tensor)
    np.save(output / 'output0.npy', raw)
    for filename, pixels in [('original.png', image), ('letterboxed.png', padded)]:
        if not cv2.imwrite(str(output / filename), pixels):
            raise OSError(f'Cannot save {filename}')
    drawn = image.copy()
    for d in detections:
        x1, y1, x2, y2 = d['box_xyxy']
        left, top, right, bottom = int(np.floor(x1)), int(np.floor(y1)), int(np.ceil(x2)), int(np.ceil(y2))
        cv2.rectangle(drawn, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(drawn, f"{d['label']} {d['confidence']:.3f}", (left, max(20, top)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 0), 1)
    if not cv2.imwrite(str(output / 'annotated.jpg'), drawn):
        raise OSError('Cannot save annotated photo')
    record = dict(schema_version=1, backend='python_onnxruntime_cpu', contract=CONTRACT,
                  model=report['model_filename'], model_sha256=report['model_sha256'],
                  input_filename=photo.name, input_sha256=sha256(photo),
                  created_utc=datetime.now(timezone.utc).isoformat(), prompts=LABELS,
                  confidence_threshold=confidence, nms_applied=False,
                  image_width=geometry['width'], image_height=geometry['height'], geometry=geometry,
                  box_format='xyxy_original_image_pixels', detection_count=len(detections),
                  detections=detections, inference_ms=elapsed,
                  prototype_shape=list(prototypes.shape), opencv_version=cv2.__version__,
                  onnxruntime_version=ort.__version__)
    (output / 'detections.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    (output / 'model.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'review.md').write_text(
        '# Reference detection review\n\n![Result](annotated.jpg)\n\n'
        '- Objects actually present:\n- Correct labels and boxes:\n- Missed objects:\n'
        '- Wrong detections:\n- Lighting / blur / hidden objects:\n\n'
        'A successful run does not establish accuracy. Zero detections does not mean a clear path.\n')
    print(f"{photo.name}: {len(detections)} detections; saved {output}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--images', required=True, nargs='+', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/onnx-references'))
    parser.add_argument('--confidence', type=float, default=0.25)
    args = parser.parse_args()
    try:
        session, report = inspect_model(args.model)
        args.output.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-'),
                                    dir=args.output))
        for index, photo in enumerate(args.images):
            run_reference(session, report, photo, root / f'{index:02d}-{photo.stem}', args.confidence)
        print(f'References retained in {root.resolve()}')
    except Exception as error:
        print(f'Reference inference failed: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
