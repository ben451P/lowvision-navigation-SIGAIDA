"""Benchmark personal-item recognition on the ORBIT validation split.

ORBIT videos were filmed by people who are blind or low vision, of their own belongings.
Each object has "clean" videos (object alone, used here for enrollment) and "clutter" videos
(object in a real room, used here as the live camera feed).

Three questions, matching how the app is used:
  A. "Which of my things is this?"  - pick the right item among the user's own enrolled items
  B. "Is this mine or a lookalike?" - the user's keys vs. another person's keys
  C. "What breaks it?"              - accuracy under blur, darkness, overexposure, distance

Run:  python eval_orbit.py --orbit ~/Downloads/validation --annotations ../../ORBIT-Dataset/data/orbit_extra_annotations.zip
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import roc_auc_score

from sigaida_personal import MODELS, make_embedder
from sigaida_personal.matcher import crop

ORBIT_FRAME_SIZE = 1080  # annotation boxes are in original-resolution pixels
SHOT_COUNTS = (1, 3, 10)

LOOKALIKE_GROUPS = {
    "keys": [("P189", "keys"), ("P194", "door keys"), ("P778", "keys"), ("P867", "front door keys")],
    "sunglasses": [("P194", "sunglasses"), ("P778", "sunglasses")],
    "wallet": [("P235", "wallet"), ("P778", "wallet")],
    "phone": [("P194", "apple mobile phone"), ("P778", "iphone 6")],
    "watch": [("P194", "wrist watch"), ("P778", "apple watch")],
    "headphones": [("P235", "bose wireless headphones"), ("P867", "headphones")],
    "remote": [("P235", "apple tv remote"), ("P867", "remote control")],
    "keyboard": [("P235", "apple wireless keyboard"), ("P579", "my keyboard")],
    "front door": [("P778", "front door"), ("P867", "my front door")],
}


@dataclass
class QueryFrame:
    path: str
    box: tuple  # x, y, w, h in original 1080 px


@dataclass
class OrbitObject:
    collector: str
    name: str
    enroll: dict = field(default_factory=dict)  # shots -> [paths]
    windows: list = field(default_factory=list)  # [[QueryFrame, ...], ...]


def evenly_spaced(items, k):
    if not items:
        return []
    return [items[min(len(items) - 1, int((i + 0.5) * len(items) / k))] for i in range(k)]


def load_orbit(root: Path, annotations: Path, n_windows: int, window_len: int, stride: int) -> list[OrbitObject]:
    ann = zipfile.ZipFile(annotations)
    ann_names = set(ann.namelist())
    objects = []
    for collector_dir in sorted(root.glob("P*")):
        for obj_dir in sorted(p for p in collector_dir.iterdir() if p.is_dir()):
            obj = OrbitObject(collector_dir.name, obj_dir.name)
            clean = [str(p) for p in sorted(obj_dir.glob("clean/*/*.jpg"))]
            obj.enroll = {k: evenly_spaced(clean, k) for k in SHOT_COUNTS}
            for video in sorted(p for p in (obj_dir / "clutter").glob("*") if p.is_dir()):
                key = f"validation/{video.name}.json"
                if key not in ann_names:
                    continue
                labels = json.loads(ann.read(key))
                frames = sorted(video.glob("*.jpg"))
                usable = {
                    i for i, f in enumerate(frames)
                    if (lab := labels.get(f.name)) and lab.get("object_bounding_box")
                    and not lab.get("object_not_present_issue")
                }
                if not usable:
                    continue
                order = sorted(usable)
                for start in evenly_spaced(order, n_windows):
                    window = []
                    for j in range(window_len):
                        i = start + j * stride
                        if i in usable:
                            b = labels[frames[i].name]["object_bounding_box"]
                            window.append(QueryFrame(str(frames[i]), (b["x"], b["y"], b["w"], b["h"])))
                    if len(window) >= 3:
                        obj.windows.append(window)
            if obj.enroll[1] and obj.windows:
                objects.append(obj)
    return objects


# ----------------------------- image variants -----------------------------

def box_crop(image: Image.Image, box) -> Image.Image:
    s = image.width / ORBIT_FRAME_SIZE
    x, y, w, h = box
    return crop(image, (x * s, y * s, (x + w) * s, (y + h) * s), pad=0.12, min_side=4) or image


def motion_blur(im: Image.Image, length: int = 15) -> Image.Image:
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1 / length
    return Image.fromarray(cv2.filter2D(np.asarray(im), -1, kernel))


DEGRADATIONS = {
    "none": lambda im: im,
    "motion blur": motion_blur,
    "out of focus": lambda im: im.filter(ImageFilter.GaussianBlur(3)),
    "dark room": lambda im: ImageEnhance.Brightness(im).enhance(0.3),
    "overexposed": lambda im: ImageEnhance.Brightness(im).enhance(2.0),
    "far away (low res)": lambda im: im.resize((28, 28), Image.BILINEAR).resize((224, 224), Image.BILINEAR),
}


def center_crop(im: Image.Image, keep: float = 0.7) -> Image.Image:
    """Enrollment stand-in for the detector's box: clean videos keep the object near the middle."""
    w, h = im.size
    box = (w * (1 - keep) / 2, h * (1 - keep) / 2, w * (1 + keep) / 2, h * (1 + keep) / 2)
    return im.crop(box).resize((224, 224), Image.BICUBIC)


def render(path: str, variant: str, box=None) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if variant == "full":
        return im
    if variant == "center":
        return center_crop(im)
    im = box_crop(im, box).resize((224, 224), Image.BICUBIC)
    return DEGRADATIONS[variant.split(":", 1)[1] if ":" in variant else "none"](im)


# ----------------------------- embedding -----------------------------

def embed_all(embedder, requests: dict, batch: int = 64) -> dict:
    """requests: key -> (path, variant, box). Returns key -> vector."""
    keys = list(requests)
    out = {}
    for i in range(0, len(keys), batch):
        chunk = keys[i:i + batch]
        vecs = embedder.embed_images([render(*requests[k]) for k in chunk], batch_size=batch)
        out.update(zip(chunk, vecs))
    return out


def build_requests(objects, degradations: bool) -> dict:
    req = {}
    for o in objects:
        for paths in o.enroll.values():
            for p in paths:
                req[(p, "full")] = (p, "full", None)
                req[(p, "center")] = (p, "center", None)
        for window in o.windows:
            for q in window:
                req[(q.path, "full")] = (q.path, "full", None)
                req[(q.path, "box")] = (q.path, "box", q.box)
                if degradations:
                    for d in DEGRADATIONS:
                        if d != "none":
                            req[(q.path, f"box:{d}")] = (q.path, f"box:{d}", q.box)
    return req


# ----------------------------- metrics -----------------------------

def window_scores(vecs, window, mode, gallery) -> np.ndarray:
    """(frames, items) best-view similarity of each query frame to each item's gallery."""
    q = np.stack([vecs[(f.path, mode)] for f in window])
    return np.stack([(q @ g.T).max(axis=1) for g in gallery], axis=1)


def task_a(objects, vecs, galleries, mode, temporal) -> float:
    by_collector = defaultdict(list)
    for o in objects:
        by_collector[o.collector].append(o)
    correct = total = 0
    for members in by_collector.values():
        gallery = [galleries[(o.collector, o.name)] for o in members]
        for idx, o in enumerate(members):
            for window in o.windows:
                s = window_scores(vecs, window, mode, gallery)
                if temporal:
                    correct += int(s.mean(axis=0).argmax() == idx)
                    total += 1
                else:
                    correct += int((s.argmax(axis=1) == idx).sum())
                    total += len(window)
    return correct / total


def chance_level(objects) -> float:
    counts = defaultdict(int)
    for o in objects:
        counts[o.collector] += 1
    windows = [(len(o.windows), counts[o.collector]) for o in objects]
    return sum(w / n for w, n in windows) / sum(w for w, _ in windows)


def task_b(objects, vecs, galleries, mode, temporal) -> dict:
    lookup = {(o.collector, o.name): o for o in objects}
    rows = []  # (group, owner, score, is_owner)
    for group, members in LOOKALIKE_GROUPS.items():
        present = [m for m in members if m in lookup]
        if len(present) < 2:
            continue
        for owner in present:
            gallery = [galleries[owner]]
            for candidate in present:
                for window in lookup[candidate].windows:
                    s = window_scores(vecs, window, mode, gallery)[:, 0]
                    scores = [s.mean()] if temporal else list(s)
                    rows += [(group, owner, float(v), candidate == owner) for v in scores]
    aucs = []
    for group, owner in {(g, o) for g, o, _, _ in rows}:
        y = [lab for g, o, _, lab in rows if (g, o) == (group, owner)]
        x = [v for g, o, v, _ in rows if (g, o) == (group, owner)]
        aucs.append(roc_auc_score(y, x))
    # Threshold chosen on the other groups only, then applied to the held-out group.
    groups = sorted({g for g, *_ in rows})
    held_out_acc = []
    for g in groups:
        train = [(v, lab) for gg, _, v, lab in rows if gg != g]
        test = [(v, lab) for gg, _, v, lab in rows if gg == g]
        thr = best_threshold(train)
        held_out_acc.append(balanced_accuracy(test, thr))
    return {
        "auc": float(np.mean(aucs)),
        "balanced_accuracy_held_out_threshold": float(np.mean(held_out_acc)),
        "global_threshold": float(best_threshold([(v, lab) for *_, v, lab in rows])),
        "groups": groups,
        "n_scores": len(rows),
    }


def task_b_corrections(objects, vecs, galleries, n_corrections: int) -> dict:
    """Mine-vs-lookalike when the user has said "not mine" to n short clips of each lookalike.

    Shared cutoff is chosen on the other groups; corrected clips are never scored.
    Decision: mine if score >= cutoff and the clip looks more like the item than like any "not mine" view.
    """
    lookup = {(o.collector, o.name): o for o in objects}
    groups = {g: [m for m in ms if m in lookup] for g, ms in LOOKALIKE_GROUPS.items()}
    groups = {g: ms for g, ms in groups.items() if len(ms) >= 2}

    def clip_score(window, gallery):
        q = np.stack([vecs[(f.path, "box")] for f in window])
        return float((q @ gallery.T).max(axis=1).mean())

    accs, found, false_yes = [], [], []
    for g, members in groups.items():
        train = [(clip_score(w, galleries[o]), c == o) for g2, ms in groups.items() if g2 != g
                 for o in ms for c in ms for w in lookup[c].windows]
        thr = best_threshold(train)
        for owner in members:
            negatives = [np.stack([vecs[(f.path, "box")] for f in w]) for c in members if c != owner
                         for w in lookup[c].windows[:n_corrections]]
            neg = np.concatenate(negatives) if negatives else None
            hits = {True: [], False: []}
            for c in members:
                skip = 0 if c == owner else n_corrections
                for w in lookup[c].windows[skip:]:
                    s = clip_score(w, galleries[owner])
                    mine = s >= thr and (neg is None or s > clip_score(w, neg))
                    hits[c == owner].append(mine)
            tpr, fpr = float(np.mean(hits[True])), float(np.mean(hits[False]))
            accs.append((tpr + 1 - fpr) / 2)
            found.append(tpr)
            false_yes.append(fpr)
    return {"balanced_accuracy": float(np.mean(accs)), "finds_own_item": float(np.mean(found)),
            "false_yours_on_lookalike": float(np.mean(false_yes))}


def balanced_accuracy(pairs, thr) -> float:
    pos = [v >= thr for v, lab in pairs if lab]
    neg = [v < thr for v, lab in pairs if not lab]
    return (np.mean(pos) + np.mean(neg)) / 2


def best_threshold(pairs) -> float:
    candidates = np.quantile([v for v, _ in pairs], np.linspace(0.01, 0.99, 197))
    return float(max(candidates, key=lambda t: balanced_accuracy(pairs, t)))


# ----------------------------- main -----------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orbit", type=Path, default=Path.home() / "Downloads/validation")
    ap.add_argument("--annotations", type=Path,
                    default=Path(__file__).resolve().parents[2] / "ORBIT-Dataset/data/orbit_extra_annotations.zip")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--windows", type=int, default=8, help="query windows per clutter video")
    ap.add_argument("--window-len", type=int, default=5, help="frames per window (~0.5 s of video)")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = ap.parse_args()

    objects = load_orbit(args.orbit, args.annotations, args.windows, args.window_len, args.stride)
    n_frames = sum(len(w) for o in objects for w in o.windows)
    print(f"{len(objects)} objects from {len({o.collector for o in objects})} people, "
          f"{sum(len(o.windows) for o in objects)} query windows / {n_frames} query frames")

    results = {"dataset": {"objects": len(objects), "people": len({o.collector for o in objects}),
                           "query_windows": sum(len(o.windows) for o in objects), "query_frames": n_frames,
                           "chance_task_a": chance_level(objects)},
               "models": {}}
    requests = build_requests(objects, degradations=True)
    for name in args.models:
        t0 = time.time()
        emb = make_embedder(name)
        vecs = embed_all(emb, requests)
        info = {"params_m": round(emb.params_m, 1), "dim": int(emb.dim),
                "latency_ms_this_mac": round(emb.latency_ms(), 1)}

        def gallery(shots, variant="center"):
            return {(o.collector, o.name): np.stack([vecs[(p, variant)] for p in o.enroll[shots]]) for o in objects}

        g1, g10_full, g10 = gallery(1, "full"), gallery(10, "full"), gallery(10)
        g10_both = {k: np.concatenate([g10_full[k], g10[k]]) for k in g10}
        info["task_a"] = {
            "1 photo, whole frame, single frame": task_a(objects, vecs, g1, "full", False),
            "10 photos, whole frame, single frame": task_a(objects, vecs, g10_full, "full", False),
            "10 photos, object crops, single frame": task_a(objects, vecs, g10, "box", False),
            "10 photos, object crops, 0.5 s of video": task_a(objects, vecs, g10, "box", True),
            "10 photos stored whole + cropped, 0.5 s of video": task_a(objects, vecs, g10_both, "box", True),
        }
        info["task_a_shots"] = {s: task_a(objects, vecs, gallery(s), "box", True) for s in SHOT_COUNTS}
        info["task_b"] = {
            "1 photo, whole frame, single frame": task_b(objects, vecs, g1, "full", False),
            "10 photos, object crops, 0.5 s of video": task_b(objects, vecs, g10, "box", True),
            "10 photos stored whole + cropped, 0.5 s of video": task_b(objects, vecs, g10_both, "box", True),
        }
        info["task_b_corrections"] = {n: task_b_corrections(objects, vecs, g10_both, n) for n in (0, 1, 2)}
        info["task_c"] = {d: task_a(objects, vecs, g10, "box" if d == "none" else f"box:{d}", False)
                          for d in DEGRADATIONS}
        if emb.supports_text:
            names = {(o.collector, o.name): emb.embed_texts([f"a photo of {o.name}"]) for o in objects}
            info["text_description"] = {
                "task_a (name only, object crop, 0.5 s)": task_a(objects, vecs, names, "box", True),
                "task_b (name only, object crop, 0.5 s)": task_b(objects, vecs, names, "box", True),
            }
        info["seconds"] = round(time.time() - t0, 1)
        results["models"][name] = info
        print(json.dumps({name: info}, indent=1, default=float))
        del emb

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "orbit_eval.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"Saved {args.out / 'orbit_eval.json'}")


if __name__ == "__main__":
    main()
