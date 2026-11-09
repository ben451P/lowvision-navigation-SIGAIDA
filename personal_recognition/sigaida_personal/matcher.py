"""Turn detector boxes + stored embeddings into "is this the user's item, and which way is it?"."""

from __future__ import annotations

import numpy as np
from PIL import Image


def item_scores(queries: np.ndarray, stored: np.ndarray) -> np.ndarray:
    """Best cosine similarity of each query vector to any stored view of the item."""
    return (queries @ stored.T).max(axis=1)


def is_mine(score: float, negative_score: float | None, threshold: float) -> bool:
    """Mine if it clears the cutoff AND looks more like the item than like any known lookalike."""
    return score >= threshold and (negative_score is None or score > negative_score)


def crop(image: Image.Image, box_xyxy, pad: float = 0.12, min_side: int = 8) -> Image.Image | None:
    x1, y1, x2, y2 = box_xyxy
    w, h = x2 - x1, y2 - y1
    x1, y1 = max(0, x1 - pad * w), max(0, y1 - pad * h)
    x2, y2 = min(image.width, x2 + pad * w), min(image.height, y2 + pad * h)
    if x2 - x1 < min_side or y2 - y1 < min_side:
        return None
    return image.crop((int(x1), int(y1), int(x2), int(y2)))


def direction(box_xyxy, image_width: int) -> str:
    """Same left/center/right convention as the hazard filter (image split in thirds)."""
    center = (box_xyxy[0] + box_xyxy[2]) / 2 / image_width
    return "left" if center < 1 / 3 else "right" if center > 2 / 3 else "center"


def proximity(box_xyxy, image_width: int, image_height: int) -> str:
    """Rough near/mid/far from how much of the frame the object fills, until real distance arrives."""
    area = (box_xyxy[2] - box_xyxy[0]) * (box_xyxy[3] - box_xyxy[1]) / (image_width * image_height)
    return "near" if area > 0.12 else "mid" if area > 0.025 else "far"


def haptic_intensity(match_confidence: float, threshold: float, near: str) -> float:
    """0..1 vibration strength: zero unless it's the user's item, stronger when confident and close."""
    if match_confidence < threshold:
        return 0.0
    certainty = min(1.0, (match_confidence - threshold) / max(1e-6, 1 - threshold) * 2)
    closeness = {"far": 0.35, "mid": 0.65, "near": 1.0}[near]
    return round(0.25 + 0.75 * certainty * closeness, 2)


class TemporalSmoother:
    """Average a candidate's score over recent frames: the app sees video, not single photos."""

    def __init__(self, alpha: float = 0.35):
        self.alpha, self.state = alpha, {}

    def update(self, key, score: float) -> float:
        prev = self.state.get(key)
        self.state[key] = score if prev is None else self.alpha * score + (1 - self.alpha) * prev
        return self.state[key]

    def keep_only(self, keys):
        self.state = {k: v for k, v in self.state.items() if k in keys}
