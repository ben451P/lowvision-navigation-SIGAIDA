"""End-to-end demo: remember a user's own item, then find it in a camera feed.

  vision team's detector (YOLOE-26n) -> our matcher (embeddings + stored items) -> direction / vibration cue

Examples
  python demo.py enroll --name "my keys" --category keys --source 0            # webcam, hold the keys up
  python demo.py enroll --name "my keys" --category keys --source path/to/frames_or_video
  python demo.py find   --name "my keys" --source 0 --show --speak             # live
  python demo.py find   --name "my keys" --source clip.mp4 --save results/demo/find.mp4
  python demo.py correct --name "my keys" --source roommates_keys.mp4 --not-mine   # "no, that's not mine"
  python demo.py list
  python demo.py delete --name "my keys"
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from sigaida_personal import (ItemStore, TemporalSmoother, crop, direction, haptic_intensity, is_mine,
                              item_scores, make_embedder, proximity)

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
DEFAULT_DB = HERE / "personal_items.db"
DEFAULT_EMBEDDER = "mobileclip2-s0"
# Shared match cutoffs measured on ORBIT (eval_orbit.py, "mine vs lookalike" task).
DEFAULT_THRESHOLDS = {"mobileclip2-s0": 0.67, "dinov2-small": 0.45, "dinov2-base": 0.49, "siglip-base": 0.81}
# Wording the detector understands better than the plain category (measured on ORBIT keys clips).
DETECTOR_PROMPTS = {"keys": ["bunch of keys", "keychain"], "key": ["bunch of keys", "keychain"]}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ----------------------------- inputs -----------------------------

def frames_from(source: str, max_seconds: float | None = None):
    """Yield BGR frames from a webcam index, a video file, an image, or a folder of images."""
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        if not cap.isOpened():
            raise SystemExit(f"Could not open camera {source}. Check camera permission for your terminal.")
        start = time.time()
        while max_seconds is None or time.time() - start < max_seconds:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
        cap.release()
        return
    path = Path(source).expanduser()
    if path.is_dir():
        for f in sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
            yield cv2.imread(str(f))
    elif path.suffix.lower() in IMAGE_EXTS:
        yield cv2.imread(str(path))
    elif path.is_file():
        cap = cv2.VideoCapture(str(path))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
        cap.release()
    else:
        raise SystemExit(f"Source not found: {source}")


def to_pil(frame_bgr) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def sharpness(image: Image.Image) -> float:
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def say(text: str, enabled: bool):
    print(f"  [voice] {text}")
    if enabled:
        subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ----------------------------- vision team's detector -----------------------------

@contextmanager
def _in_models_dir():
    MODELS_DIR.mkdir(exist_ok=True)
    previous = os.getcwd()
    os.chdir(MODELS_DIR)  # Ultralytics downloads weights and its text encoder into the working folder
    try:
        yield
    finally:
        os.chdir(previous)


class VisionDetector:
    """The vision team's YOLOE-26n with text prompts; returns their detection format.

    Runs at a low confidence on purpose: our matcher rejects wrong boxes, so the detector
    should err toward finding every candidate.
    """

    def __init__(self, category: str, conf: float = 0.05, weights: str = "yoloe-26n-seg.pt"):
        from ultralytics import YOLOE

        self.category, self.conf = category, conf
        self.prompts = DETECTOR_PROMPTS.get(category.lower(), [category])
        with _in_models_dir():
            self.model = YOLOE(weights)
            self.model.set_classes(self.prompts)

    def detect(self, frame_bgr) -> list[dict]:
        h, w = frame_bgr.shape[:2]
        scale = 640 / max(h, w) if max(h, w) < 640 else 1.0  # small frames: upscale so small items survive
        image = cv2.resize(frame_bgr, (round(w * scale), round(h * scale))) if scale != 1 else frame_bgr
        result = self.model.predict(image, conf=self.conf, imgsz=640, verbose=False)[0]
        detections = []
        for box in sorted(result.boxes, key=lambda b: -float(b.conf.item())):
            xyxy = [float(v) / scale for v in box.xyxy[0].tolist()]
            # Several prompts ("bunch of keys", "keychain") can box the same object; keep one.
            if any(iou(xyxy, d["box_xyxy"]) > 0.5 for d in detections):
                continue
            detections.append({"label": self.category, "confidence": float(box.conf.item()),
                               "box_xyxy": xyxy, "source": "detector"})
        return detections


def grid_candidates(width: int, height: int) -> list[dict]:
    """Fallback when the detector sees nothing: overlapping windows across the frame."""
    out = []
    for size in (0.5, 0.75):
        bw, bh = width * size, height * size
        for fx in (0, 0.5, 1):
            for fy in (0, 0.5, 1):
                x1, y1 = fx * (width - bw), fy * (height - bh)
                out.append({"label": "search window", "confidence": 0.0,
                            "box_xyxy": [x1, y1, x1 + bw, y1 + bh], "source": "grid"})
    return out


# ----------------------------- enroll -----------------------------

def cmd_enroll(args):
    store, embedder = ItemStore(args.db), make_embedder(args.model)
    detector = None if args.no_detector else VisionDetector(args.category, conf=args.det_conf)
    say(f"Hold your {args.category} in front of the camera and turn it slowly.", args.speak)

    candidates = []  # (frame_index, sharpness, crop, whole_frame)
    for i, frame in enumerate(frames_from(args.source, args.seconds)):
        image = to_pil(frame)
        box = None
        if detector:
            dets = detector.detect(frame)
            if dets:
                box = max(dets, key=lambda d: d["confidence"])["box_xyxy"]
        if box is None:  # user is holding the item up: the middle of the frame is the best guess
            w, h = image.size
            box = [w * 0.15, h * 0.15, w * 0.85, h * 0.85]
        c = crop(image, box)
        if c is not None:
            candidates.append((i, sharpness(c), c, image))
    if not candidates:
        raise SystemExit("No usable frames. Try better lighting or hold the item closer.")

    # Drop the blurriest 30%, then spread the kept views across the whole clip (different angles).
    cutoff = np.quantile([s for _, s, _, _ in candidates], 0.3)
    sharp = [c for c in candidates if c[1] >= cutoff] or candidates
    picks = [sharp[min(len(sharp) - 1, int((k + 0.5) * len(sharp) / args.views))] for k in range(args.views)]
    picks = list({p[0]: p for p in picks}.values())
    views = [p[2] for p in picks] + ([p[3] for p in picks] if args.store_whole else [])
    vectors = embedder.embed_images(views)

    threshold = args.threshold or DEFAULT_THRESHOLDS.get(args.model, 0.6)
    if args.name in store.names():
        store.delete(args.name)
    store.add_item(args.name, args.category, vectors, args.model, threshold, args.size_cm)
    sheet = contact_sheet([p[2] for p in picks])
    out = HERE / "results" / "demo" / f"enrolled_{slug(args.name)}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    say(f"Saved {args.name}.", args.speak)
    print(f"Enrolled {args.name!r}: {len(vectors)} views from {len(candidates)} frames "
          f"(model {args.model}, threshold {threshold}). Views saved to {out}")


def contact_sheet(images, size=160, cols=5) -> Image.Image:
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * size), (30, 30, 30))
    for k, im in enumerate(images):
        sheet.paste(im.resize((size, size)), ((k % cols) * size, (k // cols) * size))
    return sheet


def slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")


# ----------------------------- find -----------------------------

class BoxTracker:
    """Gives the same id to a box that overlaps a box from the previous frame."""

    def __init__(self):
        self.prev, self.next_id = [], 0

    def assign(self, boxes):
        ids = []
        for b in boxes:
            match = max(self.prev, key=lambda p: iou(p[1], b), default=None)
            if match and iou(match[1], b) > 0.3:
                ids.append(match[0])
            else:
                ids.append(self.next_id)
                self.next_id += 1
        self.prev = list(zip(ids, boxes))
        return ids


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def cmd_find(args):
    store = ItemStore(args.db)
    embedder = make_embedder(args.model)
    item = store.get(args.name, args.model)
    threshold = args.threshold or item.threshold
    detector = VisionDetector(item.category, conf=args.det_conf)
    smoother, tracker = TemporalSmoother(), BoxTracker()
    writer, events, last_spoken, timings = None, [], ("", 0.0), {"detector": [], "matcher": []}
    event_file = open(args.events, "w") if args.events else None
    say(f"Looking for {item.name}. Sweep the camera slowly.", args.speak)

    for i, frame in enumerate(frames_from(args.source)):
        h, w = frame.shape[:2]
        image = to_pil(frame)

        t0 = time.perf_counter()
        candidates = detector.detect(frame)
        if not candidates and not args.no_grid:
            candidates = grid_candidates(w, h)
        t1 = time.perf_counter()

        crops = [(d, crop(image, d["box_xyxy"])) for d in candidates]
        crops = [(d, c) for d, c in crops if c is not None]
        best = None
        if crops:
            vecs = embedder.embed_images([c for _, c in crops])
            scores = item_scores(vecs, item.vectors)
            neg_scores = item_scores(vecs, item.negatives) if len(item.negatives) else [None] * len(crops)
            ids = tracker.assign([d["box_xyxy"] for d, _ in crops])
            for (d, c), raw, neg, tid in zip(crops, scores, neg_scores, ids):
                tracked = d["source"] == "detector"
                d["match"] = smoother.update(tid, float(raw)) if tracked else float(raw)
                d["not_mine_match"] = None if neg is None else (
                    smoother.update(("neg", tid), float(neg)) if tracked else float(neg))
                d["mine"] = is_mine(d["match"], d["not_mine_match"], threshold)
                d["crop"] = c
            smoother.keep_only(set(ids) | {("neg", t) for t in ids})
            best = max((d for d, _ in crops), key=lambda d: (d["mine"], d["match"]))
        t2 = time.perf_counter()
        timings["detector"].append((t1 - t0) * 1000)
        timings["matcher"].append((t2 - t1) * 1000)

        mine = best is not None and best["mine"]
        event = {"frame": i, "item": item.name, "found": bool(mine), "candidates": len(candidates)}
        if best is not None:
            near = proximity(best["box_xyxy"], w, h)
            event.update({
                "match_confidence": round(best["match"], 3), "box_xyxy": [round(v, 1) for v in best["box_xyxy"]],
                "direction": direction(best["box_xyxy"], w), "proximity": near,
                "haptic_intensity": haptic_intensity(best["match"], threshold, near) if mine else 0.0,
                "box_source": best["source"],
            })
        events.append(event)
        if event_file:
            event_file.write(json.dumps(event) + "\n")

        message = guidance(item, event)
        if message != last_spoken[0] and time.time() - last_spoken[1] > args.speak_every:
            say(message, args.speak)
            last_spoken = (message, time.time())
        if mine and i % 15 == 0:
            store.log_sighting(item.item_id, event["match_confidence"], event["direction"])

        canvas = draw(frame, candidates, best, item, event, message)
        if args.save:
            if writer is None:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                         (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)
        if args.show:
            cv2.imshow("SIGAIDA personal item finder (y = yes mine, n = not mine, q = quit)", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("y"), ord("n")) and best is not None and best["source"] == "detector":
                source = "confirmed" if key == ord("y") else "not_mine"
                store.add_vectors(item.item_id, embedder.embed_images([best["crop"]]), args.model, source)
                item = store.get(args.name, args.model)
                say("Got it, that's yours." if source == "confirmed" else "Okay, I'll remember that's not yours.",
                    args.speak)
    if writer:
        writer.release()
    if event_file:
        event_file.close()
    if args.show:
        cv2.destroyAllWindows()
    summarize(item, events, timings, threshold, args)


def guidance(item, event) -> str:
    if not event.get("box_xyxy"):
        return f"No {item.category} in view. Keep sweeping."
    if not event["found"]:
        return f"I see {item.category}, but not yours."
    where = {"left": "to your left", "right": "to your right", "center": "straight ahead"}[event["direction"]]
    closeness = {"near": "close", "mid": "a few steps away", "far": "farther away"}[event["proximity"]]
    return f"Your {item.name.removeprefix('my ')}, {where}, {closeness}."


def draw(frame, candidates, best, item, event, message):
    h, w = frame.shape[:2]
    scale = 640 / max(h, w) if max(h, w) < 640 else 1.0
    canvas = cv2.resize(frame, (round(w * scale), round(h * scale))) if scale != 1 else frame.copy()
    for d in candidates:
        if "match" not in d or d["source"] == "grid" and d is not best:
            continue
        x1, y1, x2, y2 = (int(v * scale) for v in d["box_xyxy"])
        mine = d["mine"]
        color = (60, 200, 60) if mine else (90, 170, 230)
        if mine:
            label = f"YOUR {item.category.upper()} {d['match']:.2f}" if d is best else f"maybe yours {d['match']:.2f}"
        else:
            label = f"{item.category}: not yours {d['match']:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3 if d is best and mine else 1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 8, ty), (25, 25, 25), -1)
        cv2.putText(canvas, label, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    H, W = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (W, 34), (25, 25, 25), -1)
    cv2.putText(canvas, message, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    intensity = event.get("haptic_intensity", 0.0)
    cv2.rectangle(canvas, (0, H - 26), (W, H), (25, 25, 25), -1)
    cv2.rectangle(canvas, (110, H - 18), (110 + int((W - 130) * intensity), H - 8), (60, 200, 60), -1)
    cv2.putText(canvas, f"vibration {int(intensity * 100)}%", (8, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1)
    return canvas


def summarize(item, events, timings, threshold, args):
    n = len(events)
    found = sum(e["found"] for e in events)
    seen = sum("box_xyxy" in e for e in events)
    print(f"\n{item.name}: frames={n}  candidate seen={seen}  reported as yours={found} ({found / max(n, 1):.0%})"
          f"  threshold={threshold}")
    print(f"timing per frame on this computer: detector {np.mean(timings['detector']):.0f} ms, "
          f"our matcher {np.mean(timings['matcher']):.0f} ms")
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(json.dumps({
            "item": item.name, "source": str(args.source), "frames": n, "frames_with_candidate": seen,
            "frames_reported_yours": found, "fraction_reported_yours": found / max(n, 1), "threshold": threshold,
            "detector_ms": float(np.mean(timings["detector"])), "matcher_ms": float(np.mean(timings["matcher"])),
        }, indent=2))


# ----------------------------- corrections -----------------------------

def cmd_correct(args):
    """Teach from a clip: "--not-mine" for a lookalike the app wrongly called yours, "--confirm" for yours."""
    store, embedder = ItemStore(args.db), make_embedder(args.model)
    item = store.get(args.name, args.model)
    detector = VisionDetector(item.category, conf=args.det_conf)
    picks = []  # (sharpness, crop): the box the app would have pointed the user to in each frame
    for frame in frames_from(args.source):
        image = to_pil(frame)
        crops = [c for d in detector.detect(frame) if (c := crop(image, d["box_xyxy"])) is not None]
        if crops:
            scores = item_scores(embedder.embed_images(crops), item.vectors)
            best = crops[int(np.argmax(scores))]
            picks.append((sharpness(best), best))
    if not picks:
        raise SystemExit(f"The detector found no {item.category} in that clip.")
    cutoff = np.quantile([s for s, _ in picks], 0.3)
    sharp = [c for s, c in picks if s >= cutoff] or [c for _, c in picks]
    chosen = [sharp[min(len(sharp) - 1, int((k + 0.5) * len(sharp) / args.views))] for k in range(args.views)]
    source = "not_mine" if args.not_mine else "confirmed"
    store.add_vectors(item.item_id, embedder.embed_images(chosen), args.model, source)
    print(f"Added {len(chosen)} '{source}' views to {item.name!r} from {len(picks)} frames.")


# ----------------------------- list / delete -----------------------------

def cmd_list(args):
    rows = ItemStore(args.db).summary()
    if not rows:
        print("No saved items.")
    for name, category, thr, model, mine, not_mine in rows:
        print(f"{name:25s} category={category:12s} threshold={thr:.2f} model={model} "
              f"views={mine} not-mine lookalikes={not_mine}")


def cmd_delete(args):
    print("Deleted." if ItemStore(args.db).delete(args.name) else f"No item called {args.name!r}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--model", default=DEFAULT_EMBEDDER, help="embedder used for our matching step")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("enroll", help="remember a personal item")
    e.add_argument("--name", required=True, help='what the user calls it, e.g. "my keys"')
    e.add_argument("--category", required=True, help="what the detector should look for, e.g. keys")
    e.add_argument("--source", required=True, help="camera index (0), video file, image, or folder of images")
    e.add_argument("--seconds", type=float, default=6, help="capture length when using a camera")
    e.add_argument("--views", type=int, default=10)
    e.add_argument("--store-whole", action="store_true", help="also store whole-frame views")
    e.add_argument("--size-cm", type=float, help="real size, for the vision team's distance formula")
    e.add_argument("--threshold", type=float)
    e.add_argument("--det-conf", type=float, default=0.05)
    e.add_argument("--no-detector", action="store_true", help="use the middle of the frame instead")
    e.add_argument("--speak", action="store_true")
    e.set_defaults(func=cmd_enroll)

    f = sub.add_parser("find", help="find a saved item in a camera feed, video, or image folder")
    f.add_argument("--name", required=True)
    f.add_argument("--source", required=True)
    f.add_argument("--save", help="write an annotated .mp4")
    f.add_argument("--fps", type=float, default=10)
    f.add_argument("--events", help="write per-frame JSON events (hand-off format for the iOS team)")
    f.add_argument("--summary", help="write a JSON summary")
    f.add_argument("--threshold", type=float)
    f.add_argument("--det-conf", type=float, default=0.05)
    f.add_argument("--no-grid", action="store_true", help="don't search the frame when the detector finds nothing")
    f.add_argument("--show", action="store_true")
    f.add_argument("--speak", action="store_true")
    f.add_argument("--speak-every", type=float, default=2.5)
    f.set_defaults(func=cmd_find)

    c = sub.add_parser("correct", help='teach from a clip: "not mine" lookalike or "yes, mine"')
    c.add_argument("--name", required=True)
    c.add_argument("--source", required=True)
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--not-mine", action="store_true")
    g.add_argument("--confirm", action="store_true")
    c.add_argument("--views", type=int, default=5)
    c.add_argument("--det-conf", type=float, default=0.05)
    c.set_defaults(func=cmd_correct)

    sub.add_parser("list", help="show saved items").set_defaults(func=cmd_list)
    d = sub.add_parser("delete", help="forget a saved item")
    d.add_argument("--name", required=True)
    d.set_defaults(func=cmd_delete)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
