#!/usr/bin/env python
"""Persist personal-item vectors and metadata in SQLite.

Matches use the larger of cosine similarity to the mean prototype and to any
stored example. Encoder names guard against mixing incompatible vectors.
Run the storage smoke test with: python -m ml.item_store
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass

import numpy as np


def l2(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


@dataclass
class Item:
    item_id: int
    label: str
    category: str | None
    threshold: float
    real_size_cm: float | None
    stored: np.ndarray  # (M, D) L2-normalised
    prototype: np.ndarray  # (D,) L2-normalised


class ItemStore:
    MAX_PER_ITEM = 20  # cap stored embeddings per item (report section 4)

    def __init__(self, path: str = "personal_items.db", model_version: str = "unknown"):
        self.con = sqlite3.connect(path)
        self.model_version = model_version
        self.con.executescript(
            """CREATE TABLE IF NOT EXISTS items(
                 item_id INTEGER PRIMARY KEY, spoken_label TEXT UNIQUE, detector_category TEXT,
                 threshold REAL, real_size_cm REAL, model_version TEXT,
                 last_seen_location TEXT, last_seen_time REAL);
               CREATE TABLE IF NOT EXISTS embeddings(
                 item_id INTEGER, vec BLOB, source TEXT, created REAL);"""
        )

    # ---------------------------------------------------------------- enrolment
    def add_item(self, label: str, vecs, detector_category: str | None = None, threshold: float = 0.58,
                 real_size_cm: float | None = None) -> int:
        vectors = [l2(v).tobytes() for v in vecs]
        if not vectors:
            raise ValueError("Enrollment requires at least one embedding.")
        now = time.time()
        # Preserve the item's ID and replace its vectors atomically. INSERT OR REPLACE
        # previously allocated a new ID and left the old vectors orphaned.
        with self.con:
            self.con.execute(
                """INSERT INTO items(spoken_label, detector_category, threshold, real_size_cm, model_version)
                   VALUES (?,?,?,?,?) ON CONFLICT(spoken_label) DO UPDATE SET
                   detector_category=excluded.detector_category, threshold=excluded.threshold,
                   real_size_cm=excluded.real_size_cm, model_version=excluded.model_version,
                   last_seen_location=NULL, last_seen_time=NULL""",
                (label, detector_category, threshold, real_size_cm, self.model_version))
            item_id = self.con.execute("SELECT item_id FROM items WHERE spoken_label=?", (label,)).fetchone()[0]
            self.con.execute("DELETE FROM embeddings WHERE item_id=?", (item_id,))
            self.con.executemany("INSERT INTO embeddings VALUES (?,?,?,?)",
                                 [(item_id, v, "enroll", now) for v in vectors])
        return item_id

    def delete(self, label: str) -> bool:
        row = self.con.execute("SELECT item_id FROM items WHERE spoken_label=?", (label,)).fetchone()
        if row is None:
            return False
        with self.con:
            self.con.execute("DELETE FROM embeddings WHERE item_id=?", (row[0],))
            self.con.execute("DELETE FROM items WHERE item_id=?", (row[0],))
        return True

    def add_confirmed(self, label: str, vec, min_similarity: float = 0.8) -> bool:
        """Grow an item's memory from a confirmed sighting. Refuses vectors that do not already match the item
        well (drift guard) and drops the most redundant stored vector once the cap is reached."""
        item = self.get(label)
        v = l2(vec)
        if float((item.stored @ v).max()) < min_similarity:
            return False
        if len(item.stored) >= self.MAX_PER_ITEM:
            sims = item.stored @ item.stored.T
            np.fill_diagonal(sims, -1)
            redundant = int(sims.max(1).argmax())  # the vector closest to another stored one
            rows = self.con.execute("SELECT rowid FROM embeddings WHERE item_id=? ORDER BY rowid", (item.item_id,)).fetchall()
            self.con.execute("DELETE FROM embeddings WHERE rowid=?", (rows[redundant][0],))
        self.con.execute("INSERT INTO embeddings VALUES (?,?,?,?)", (item.item_id, v.tobytes(), "confirmed", time.time()))
        self.con.commit()
        return True

    def set_last_seen(self, label: str, location: str):
        self.con.execute("UPDATE items SET last_seen_location=?, last_seen_time=? WHERE spoken_label=?", (location, time.time(), label))
        self.con.commit()

    # ---------------------------------------------------------------- lookup
    def labels(self) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT spoken_label FROM items ORDER BY item_id")]

    def get(self, label: str) -> Item:
        row = self.con.execute(
            "SELECT item_id, detector_category, threshold, real_size_cm, model_version FROM items WHERE spoken_label=?", (label,)).fetchone()
        if row is None:
            raise KeyError(label)
        item_id, category, thr, size, mv = row
        if mv != self.model_version:
            raise ValueError(f"item '{label}' was embedded with {mv}, store is {self.model_version}: re-enrol or regenerate")
        vecs = [np.frombuffer(b, dtype=np.float32) for (b,) in self.con.execute("SELECT vec FROM embeddings WHERE item_id=? ORDER BY rowid", (item_id,))]
        stored = np.stack(vecs)
        return Item(item_id, label, category, thr, size, stored, l2(stored.mean(0)))

    # ---------------------------------------------------------------- matching
    @staticmethod
    def scores(candidate_vecs, item: Item) -> np.ndarray:
        """Per candidate: max(cosine to prototype, max cosine over stored embeddings)."""
        C = np.stack([l2(v) for v in candidate_vecs])
        return np.maximum(C @ item.prototype, (C @ item.stored.T).max(1))

    def match(self, candidate_vecs, item: Item):
        """Index of the best candidate if it clears the item's threshold, else None; plus the best score."""
        if len(candidate_vecs) == 0:
            return None, 0.0
        s = self.scores(candidate_vecs, item)
        i = int(s.argmax())
        return (i if s[i] >= item.threshold else None), float(s[i])


if __name__ == "__main__":  # smoke test with random vectors
    import os, tempfile

    path = os.path.join(tempfile.mkdtemp(), "t.db")
    st = ItemStore(path, model_version="test")
    rng = np.random.default_rng(0)
    base = rng.normal(size=16)
    st.add_item("mug", [base + 0.1 * rng.normal(size=16) for _ in range(5)], detector_category="cup", threshold=0.9, real_size_cm=9.5)
    item = st.get("mug")
    cands = [rng.normal(size=16), base + 0.05 * rng.normal(size=16), rng.normal(size=16)]
    idx, score = st.match(cands, item)
    assert idx == 1, (idx, score)
    assert st.add_confirmed("mug", cands[1]) and not st.add_confirmed("mug", cands[0])
    for _ in range(30):
        st.add_confirmed("mug", base + 0.05 * rng.normal(size=16))
    assert len(st.get("mug").stored) <= ItemStore.MAX_PER_ITEM
    st2 = ItemStore(path, model_version="other")
    try:
        st2.get("mug"); raise SystemExit("model_version guard failed")
    except ValueError:
        pass
    print(f"item_store OK: matched candidate {idx} at {score:.3f}, {len(st.get('mug').stored)} stored vectors, labels={st.labels()}")
