#!/usr/bin/env python
"""Identify an enrolled item among crops supplied by perception.

Use enroll() once, identify() for each candidate batch, and confirm() only for a
verified sighting. See docs/integration.md. Scores are similarities, not probabilities.
"""
from __future__ import annotations

import os

import numpy as np

from ml.embeddings import Embedder, pick_device
from ml.images import blank_background
from ml.item_store import ItemStore  # noqa: E402


class PersonalIdentifier:
    def __init__(self, db_path: str, embedder: str = "dinov2-small+siglip-base@0.85", device: str | None = None, threshold: float = 0.6):
        self.device = device or pick_device()
        self.embedder_name = embedder
        self.embedder = Embedder(embedder, self.device, "cls")
        self.store = ItemStore(db_path, model_version=embedder)
        self.default_threshold = threshold
        self._track_cache: dict = {}  # track_id -> embedding

    # ------------------------------------------------------------ embedding
    def _prep(self, crops, masks=None):
        ims = [c.convert("RGB") for c in crops]
        if masks is not None:
            ims = [blank_background(c, m) if m is not None else c for c, m in zip(ims, masks)]
        return ims

    def embed(self, crops, masks=None, track_ids=None) -> np.ndarray:
        ims = self._prep(crops, masks)
        if track_ids is None:
            return self.embedder.embed(ims)
        out = [None] * len(ims)
        todo = [i for i, t in enumerate(track_ids) if t is None or t not in self._track_cache]
        if todo:
            E = self.embedder.embed([ims[i] for i in todo])
            for i, e in zip(todo, E):
                out[i] = e
                if track_ids[i] is not None:
                    self._track_cache[track_ids[i]] = e
        for i, t in enumerate(track_ids):
            if out[i] is None:
                out[i] = self._track_cache[t]
        return np.stack(out)

    # ------------------------------------------------------------ API
    def enroll(self, label: str, crops, masks=None, category: str | None = None, real_size_cm: float | None = None,
               threshold: float | None = None) -> int:
        E = self.embed(crops, masks)
        return self.store.add_item(label, E, detector_category=category,
                                   threshold=self.default_threshold if threshold is None else threshold,
                                   real_size_cm=real_size_cm)

    def items(self) -> list[str]:
        return self.store.labels()

    def category_for(self, label: str) -> str | None:
        return self.store.get(label).category

    def identify(self, label: str, crops, masks=None, track_ids=None) -> dict:
        item = self.store.get(label)
        if len(crops) == 0:
            return {"index": None, "score": 0.0, "scores": [], "threshold": item.threshold, "real_size_cm": item.real_size_cm}
        E = self.embed(crops, masks, track_ids)
        scores = self.store.scores(E, item)
        i = int(scores.argmax())
        return {"index": i if scores[i] >= item.threshold else None, "score": float(scores[i]),
                "scores": [float(v) for v in scores], "threshold": item.threshold, "real_size_cm": item.real_size_cm}

    def confirm(self, label: str, crop, mask=None) -> bool:
        """The user (or a very confident match) confirmed this crop is the item: remember it, drift-guarded."""
        return self.store.add_confirmed(label, self.embed([crop], [mask] if mask is not None else None)[0])


if __name__ == "__main__":  # smoke test on DreamBooth photos: enroll 3 items, identify among crops of the same kind
    import glob, tempfile
    from ml.images import open_image

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dreambooth", "dataset")
    ident = PersonalIdentifier(os.path.join(tempfile.mkdtemp(), "t.db"), embedder="dinov2-small")
    for label, cat in (("dog", "dog"), ("dog2", "dog"), ("shiny_sneaker", "sneaker")):
        photos = sorted(glob.glob(os.path.join(root, label, "*.jpg")))
        ident.enroll(label, [open_image(p) for p in photos[1:]], category=cat, threshold=0.42)
    # frame: the detector returned four "dog" crops; which one is my dog?
    cands = [open_image(sorted(glob.glob(os.path.join(root, d, "*.jpg")))[0]) for d in ("dog3", "dog", "dog5", "dog2")]
    r = ident.identify("dog", cands, track_ids=[10, 11, 12, 13])
    r2 = ident.identify("dog2", cands, track_ids=[10, 11, 12, 13])  # cached embeddings, no re-embedding
    print("my dog is crop", r["index"], "scores", [round(v, 2) for v in r["scores"]])
    print("dog2 is crop", r2["index"], "scores", [round(v, 2) for v in r2["scores"]])
    assert r["index"] == 1 and r2["index"] == 3, (r, r2)
    r3 = ident.identify("dog", [cands[0], cands[2]])  # my dog is not in view
    print("dog absent ->", r3["index"], "best", round(r3["score"], 2))
    print("personal_identifier OK")
