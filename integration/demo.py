"""Terminal fallback: python3 -m integration.demo --replay"""
import argparse
import base64
from pathlib import Path
import time
import uuid
from integration.server import Detector, Runtime, ROOT, Recognition

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--target', default='water bottle')
    parser.add_argument('--personal-name', default='')
    parser.add_argument('--personal-db')
    parser.add_argument('--embedder', default='mobileclip2-s0')
    args = parser.parse_args()
    if not args.replay and not (args.model and args.image):
        parser.error('Choose --replay or supply both --model and --image')
    if args.replay and (args.model or args.image or args.personal_name):
        parser.error('Replay uses synthetic bottle/chair scenarios; omit live options')
    detector = None
    try:
        detector = None if args.replay else Detector(args.model.resolve(), ROOT/'perception/build/detect_worker')
        recognition = Recognition(args.personal_db, args.embedder) if args.personal_db else None
        runtime = Runtime(args.replay, detector, recognition)
        session = str(uuid.uuid4())
        for step in range(5 if args.replay else 1):
            body = dict(step=step, sessionID=session, frameID=step+1, timestamp=time.monotonic(),
                        trackingNormal=True, target=args.target, personalName=args.personal_name)
            if args.image:
                body['image'] = base64.b64encode(args.image.read_bytes()).decode()
            result = runtime.handle('/replay' if args.replay else '/frame', body)
            print(f"[{result['status']}] {result['message']}")
    finally:
        if detector: detector.close()

if __name__ == '__main__': main()
