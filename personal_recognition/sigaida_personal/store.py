"""On-device store of the user's personal items: one row per item, several embeddings per item."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS items(
    item_id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,          -- what the user calls it: "my keys"
    category TEXT NOT NULL,             -- what the detector looks for: "keys"
    threshold REAL NOT NULL,            -- match cutoff for this item
    real_size_cm REAL,                  -- optional; lets the vision team use known-size distance
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings(
    item_id INTEGER NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    model TEXT NOT NULL,                -- vectors from different models are never compared
    vec BLOB NOT NULL,
    source TEXT NOT NULL,               -- "enroll", "confirmed" (user said yes), "not_mine" (user said no)
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sightings(
    item_id INTEGER NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    seen REAL NOT NULL,
    confidence REAL NOT NULL,
    direction TEXT NOT NULL
);
"""

MAX_EMBEDDINGS_PER_ITEM = 30


@dataclass
class Item:
    item_id: int
    name: str
    category: str
    threshold: float
    real_size_cm: float | None
    vectors: np.ndarray     # views of the user's item
    negatives: np.ndarray   # lookalikes the user said were not theirs (may be empty)


class ItemStore:
    def __init__(self, path: str | Path = "personal_items.db"):
        self.con = sqlite3.connect(str(path))
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)

    def add_item(self, name, category, vectors, model, threshold=0.6, real_size_cm=None) -> int:
        cur = self.con.execute(
            "INSERT INTO items(name, category, threshold, real_size_cm, created) VALUES (?,?,?,?,?)",
            (name, category, threshold, real_size_cm, time.time()),
        )
        self.add_vectors(cur.lastrowid, vectors, model, "enroll")
        return cur.lastrowid

    def add_vectors(self, item_id, vectors, model, source):
        now = time.time()
        self.con.executemany(
            "INSERT INTO embeddings VALUES (?,?,?,?,?)",
            [(item_id, model, np.asarray(v, np.float32).tobytes(), source, now) for v in vectors],
        )
        # Keep the enrollment views; past the cap, drop the oldest views of the same kind.
        self.con.execute(
            """DELETE FROM embeddings WHERE rowid IN (
                 SELECT rowid FROM embeddings WHERE item_id=? AND model=? AND source=?
                 ORDER BY created ASC
                 LIMIT max(0, (SELECT count(*) FROM embeddings WHERE item_id=? AND model=? AND source=?) - ?))""",
            (item_id, model, source, item_id, model, source, MAX_EMBEDDINGS_PER_ITEM if source != "enroll" else 10**6),
        )
        self.con.commit()

    def get(self, name: str, model: str) -> Item:
        row = self.con.execute(
            "SELECT item_id, name, category, threshold, real_size_cm FROM items WHERE name=?", (name,)
        ).fetchone()
        if row is None:
            raise KeyError(f"No saved item called {name!r}. Saved items: {', '.join(self.names()) or 'none'}")
        rows = self.con.execute(
            "SELECT vec, source FROM embeddings WHERE item_id=? AND model=?", (row[0], model)
        ).fetchall()
        mine = [np.frombuffer(b, np.float32) for b, s in rows if s != "not_mine"]
        if not mine:
            raise KeyError(f"{name!r} was enrolled with a different model; re-enroll it with {model}")
        others = [np.frombuffer(b, np.float32) for b, s in rows if s == "not_mine"]
        negatives = np.stack(others) if others else np.zeros((0, mine[0].shape[0]), np.float32)
        return Item(*row, vectors=np.stack(mine), negatives=negatives)

    def names(self) -> list[str]:
        return [n for (n,) in self.con.execute("SELECT name FROM items ORDER BY name")]

    def summary(self) -> list[tuple]:
        return self.con.execute(
            """SELECT i.name, i.category, i.threshold, e.model,
                      sum(e.source != 'not_mine'), sum(e.source = 'not_mine')
               FROM items i LEFT JOIN embeddings e USING(item_id)
               GROUP BY i.item_id, e.model ORDER BY i.name"""
        ).fetchall()

    def delete(self, name: str) -> bool:
        cur = self.con.execute("DELETE FROM items WHERE name=?", (name,))
        self.con.commit()
        return cur.rowcount > 0

    def log_sighting(self, item_id: int, confidence: float, direction: str):
        self.con.execute("INSERT INTO sightings VALUES (?,?,?,?)", (item_id, time.time(), confidence, direction))
        self.con.commit()
