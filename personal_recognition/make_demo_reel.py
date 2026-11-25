"""Stitch the run_demo_orbit.sh outputs into one captioned video for the presentation."""

import json
from pathlib import Path

import cv2
import numpy as np

DEMO = Path(__file__).parent / "results" / "demo"
SIZE, FPS, SECONDS_PER_CARD, MAX_CLIP_FRAMES = 640, 12, 3, 120

SCENES = [
    ("keys_owner", "1. The user's own keys, in a messy room",
     "Saved once from 10 views. The detector finds keys; we confirm they're the user's."),
    ("keys_other_before", "2. Someone else's keys",
     "Without any correction, a wrong box still passes the shared cutoff."),
    ("keys_other_after", "3. After the user says \"not mine\" once",
     "Taught on a different clip of the same person's keys. Same test clip as scene 2."),
    ("keys_owner_after", "4. The user's own keys again",
     "The correction did not stop it from finding the right keys."),
    ("wallet_owner", "5. A second item: the user's wallet", "Same pipeline, different category."),
]


def card(lines, sub=None):
    img = np.full((SIZE, SIZE, 3), 25, np.uint8)
    y = SIZE // 2 - 30 * len(lines)
    for text in lines:
        cv2.putText(img, text, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        y += 44
    if sub:
        for text in wrap(sub, 52):
            y += 8
            cv2.putText(img, text, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 190, 190), 1, cv2.LINE_AA)
            y += 26
    return img


def wrap(text, width):
    words, lines, line = text.split(), [], ""
    for w in words:
        if len(line) + len(w) + 1 > width:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    return lines + [line]


def main():
    out = DEMO / "demo_reel.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (SIZE, SIZE))
    for frame in [card(["Finding YOUR things, not just things"],
                       "SIGAIDA - Personalized Object Recognition. Vision team's YOLOE-26n finds candidates; "
                       "our MobileCLIP2-S0 matcher decides which one belongs to the user. "
                       "ORBIT videos filmed by blind/low-vision people.")]* (FPS * SECONDS_PER_CARD + FPS):
        writer.write(frame)
    for name, heading, sub in SCENES:
        summary = json.loads((DEMO / f"{name}.json").read_text())
        result = f"Said \"yours\" in {summary['fraction_reported_yours']:.0%} of {summary['frames']} frames"
        for frame in [card([heading], f"{sub} Result: {result}.")] * (FPS * SECONDS_PER_CARD):
            writer.write(frame)
        cap = cv2.VideoCapture(str(DEMO / f"{name}.mp4"))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        keep = set(np.linspace(0, total - 1, min(total, MAX_CLIP_FRAMES)).astype(int))
        for i in range(total):
            ok, frame = cap.read()
            if not ok:
                break
            if i in keep:
                writer.write(cv2.resize(frame, (SIZE, SIZE)))
        cap.release()
    writer.release()
    print("Saved", out)


if __name__ == "__main__":
    main()
