
CREATE TABLE IF NOT EXISTS objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    category TEXT NOT NULL,

    object_type TEXT NOT NULL
        CHECK (object_type IN ('GENERAL', 'PERSONALIZED')),

    personalized_id TEXT,

    x REAL NOT NULL,
    y REAL NOT NULL,
    z REAL NOT NULL,

    confidence REAL
        CHECK (confidence IS NULL OR
               confidence BETWEEN 0 AND 1),

    localization_method TEXT
        CHECK (localization_method IS NULL OR
               localization_method IN (
                   'DEPTH', 'RAYCAST', 'TRIANGULATION'
               )),

    last_seen INTEGER NOT NULL,
    session_id TEXT NOT NULL,

    CHECK (
        (object_type = 'GENERAL' AND personalized_id IS NULL)
        OR
        (object_type = 'PERSONALIZED' AND personalized_id IS NOT NULL)
    )
);
