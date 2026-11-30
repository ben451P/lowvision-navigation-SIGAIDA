"""Local Mac companion; run `python3 -m integration.server --replay`."""
import argparse
import base64
import json
import os
from pathlib import Path
import secrets
import select
import subprocess
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from integration.pipeline import Pipeline, REPLAY_CLASSES, replay_frame, canonical
from integration.model_assets import deployment_manifest

ROOT = Path(__file__).resolve().parents[1]

class Detector:
    def __init__(self, model, worker):
        manifest = deployment_manifest(model)
        self.proc = subprocess.Popen([str(worker), str(model)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            ready = self.read(60)
            if not ready.get('ready'):
                raise RuntimeError('Detector did not initialize')
            self.classes = ready['classes']
            if self.classes != manifest['classes']:
                raise ValueError('Model metadata and manifest vocabularies differ')
        except Exception:
            self.close()
            raise

    def read(self, timeout=15):
        if not select.select([self.proc.stdout], [], [], timeout)[0]:
            self.close()
            raise RuntimeError('Detector timed out; restart the companion')
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('Detector exited; inspect the Mac terminal')
        result = json.loads(line)
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def detect(self, image):
        with tempfile.NamedTemporaryFile(suffix='.jpg') as f:
            f.write(image)
            f.flush()
            self.proc.stdin.write(f.name+'\n')
            self.proc.stdin.flush()
            return self.read()

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()

class Recognition:
    """Use the latest team's encoder, negative-example matching and SQLite store."""
    def __init__(self, db, model):
        from personal_recognition.sigaida_personal.embedders import make_embedder
        from personal_recognition.sigaida_personal.store import ItemStore
        self.embedder = make_embedder(model)
        self.store = ItemStore(db)
        self.model = model

    def crops(self, image, detections, category):
        from io import BytesIO
        from PIL import Image
        from personal_recognition.sigaida_personal.matcher import crop
        im = Image.open(BytesIO(image)).convert('RGB')
        indices, crops = [], []
        for i, d in enumerate(detections):
            if canonical(d['class']) == canonical(category) and d['conf'] >= .25:
                part = crop(im, d['bbox'])
                if part is not None:
                    indices.append(i)
                    crops.append(part)
        return indices, crops

    def enroll(self, image, detections, label, category):
        _, crops = self.crops(image, detections, category)
        if len(crops) != 1:
            raise ValueError('Show exactly one object of the chosen category to enroll')
        if label in self.store.names():
            item = self.store.get(label, self.model)
            if canonical(item.category) != canonical(category):
                raise ValueError('This personal name already has a different category')
            self.store.add_vectors(item.item_id, self.embedder.embed_images(crops), self.model, 'enroll')
        else:
            self.store.add_item(label, canonical(category), self.embedder.embed_images(crops), self.model)
        return dict(message=f'Saved a view of {label}. Capture 3–5 different views.', status='enrolled')

    def identify(self, image, detections, label):
        from personal_recognition.sigaida_personal.matcher import item_scores, is_mine
        item = self.store.get(label, self.model)
        indices, crops = self.crops(image, detections, item.category)
        if not crops:
            return item.category, -1
        embeddings = self.embedder.embed_images(crops)
        scores = item_scores(embeddings, item.vectors)
        negatives = item_scores(embeddings, item.negatives) if len(item.negatives) else None
        accepted = [i for i, score in enumerate(scores)
                    if is_mine(score, None if negatives is None else negatives[i], item.threshold)]
        best = max(accepted, key=lambda i: scores[i], default=None)
        return item.category, -1 if best is None else indices[best]

class Runtime:
    def __init__(self, replay=False, detector=None, recognition=None, db=':memory:'):
        self.replay, self.detector, self.recognition = replay, detector, recognition
        self.pipeline = Pipeline(db)

    def handle(self, path, body):
        if path == '/replay':
            if not self.replay:
                raise ValueError('Replay is disabled on the live companion')
            frame = replay_frame(int(body.get('step', 0)), body['sessionID'],
                                 int(body['frameID']), time.monotonic())
            return self.pipeline.process(frame, body.get('target', 'bottle'), REPLAY_CLASSES)
        if path == '/sample':
            result = self.handle('/frame', dict(
                image=base64.b64encode((ROOT/'perception/assets/original.png').read_bytes()).decode(),
                sessionID=body['sessionID'], frameID=body['frameID'], timestamp=time.monotonic(),
                target='person', trackingNormal=True))
            result['source'] = 'sample'
            result['message'] = 'Sample photo: ' + result['message']
            return result
        if path not in ('/frame', '/enroll'):
            raise ValueError('Unknown endpoint')
        if self.replay or not self.detector:
            raise ValueError('Camera inference requires a companion started with --model')
        image = base64.b64decode(body['image'], validate=True)
        if len(image) > 6*1024*1024:
            raise ValueError('Image too large')
        if path == '/enroll' and not self.recognition:
            raise ValueError('Personal recognition is disabled; restart with --personal-db')
        frame = self.detector.detect(image)
        for key in ('sessionID', 'frameID', 'timestamp', 'trackingNormal', 'portrait',
                    'intrinsics', 'cameraToWorld', 'depth'):
            if key in body:
                frame[key] = body[key]
        frame['source'] = 'live'
        target, selected = body['target'], None
        personal = body.get('personalName', '').strip()
        if personal:
            if not self.recognition:
                raise ValueError('Personal recognition is not enabled on the Mac')
            if path == '/enroll':
                return self.recognition.enroll(image, frame['detections'], personal, target)
            target, selected = self.recognition.identify(image, frame['detections'], personal)
        elif path == '/enroll':
            raise ValueError('Enter a personal item name')
        if body.get('imageRotated'):
            width, height = frame['image_w'], frame['image_h']
            for d in frame['detections']:
                x1, y1, x2, y2 = d['bbox']
                d['bbox'] = [y1, width-x2, y2, width-x1]
            frame['image_w'], frame['image_h'] = height, width
        result = self.pipeline.process(frame, target, self.detector.classes, selected, identity=personal or None)
        if personal:
            result['personalName'] = personal
            if result['status'] in ('found', 'searching'):
                result['message'] = result['message'].replace(canonical(target), personal)
        return result

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def send_json(self, code, data):
        payload = json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def authorized(self):
        return secrets.compare_digest(self.headers.get('Authorization', ''), 'Bearer '+self.server.token)

    def do_GET(self):
        if not self.authorized():
            return self.send_json(401, {'error': 'Pairing token required'})
        self.send_json(200, dict(mode='replay' if self.server.runtime.replay else 'live',
                                 recognition=self.server.runtime.recognition is not None,
                                 classes=REPLAY_CLASSES if self.server.runtime.replay else self.server.runtime.detector.classes))

    def do_POST(self):
        if not self.authorized():
            return self.send_json(401, {'error': 'Pairing token required'})
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 10*1024*1024:
                raise ValueError('Invalid request size')
            body = json.loads(self.rfile.read(size))
            result = self.server.runtime.handle(self.path, body)
            self.send_json(200, result)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            self.send_json(400, {'error': str(exc)})
        except Exception as exc:
            print(f'Request failed: {exc}', flush=True)
            self.send_json(503, {'error': 'Backend unavailable. Check the Mac terminal.'})

    def log_message(self, fmt, *args):
        pass  # Do not log images, credentials or item names.

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--replay', action='store_true')
    modes.add_argument('--model', type=Path)
    parser.add_argument('--worker', type=Path, default=ROOT/'perception/build/detect_worker')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--personal-db')
    parser.add_argument('--embedder', default='mobileclip2-s0')
    args = parser.parse_args()
    detector = None
    try:
        if args.model:
            detector = Detector(args.model.resolve(), args.worker.resolve())
        recognition = Recognition(args.personal_db, args.embedder) if args.personal_db else None
        server = HTTPServer((args.host, args.port), Handler)
        server.runtime = Runtime(args.replay, detector, recognition)
        server.token = os.getenv('SIGAIDA_TOKEN') or secrets.token_hex(4)
        print(f"Companion ready ({'REPLAY — simulated measurements' if args.replay else 'LIVE'}), port {args.port}", flush=True)
        print(f'Pairing token: {server.token}', flush=True)
        if detector:
            print('Supported targets: '+', '.join(detector.classes), flush=True)
        print('For iPhone use --host 0.0.0.0 and the Mac Wi-Fi IP on a trusted network.', flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if detector:
            detector.close()

if __name__ == '__main__':
    main()
