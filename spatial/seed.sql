
INSERT INTO objects (
    category, object_type, personalized_id,
    x, y, z,
    confidence, localization_method,
    last_seen, session_id
)
VALUES (
    'door', 'GENERAL', NULL,
    2.3, 0.8, -4.1,
    0.92, 'RAYCAST',
    unixepoch(), 'session_001'
);

INSERT INTO objects (
    category, object_type, personalized_id,
    x, y, z,
    confidence, localization_method,
    last_seen, session_id
)
VALUES (
    'water_bottle', 'PERSONALIZED', 'bottle_001',
    1.2, 0.7, -2.8,
    0.87, 'DEPTH',
    unixepoch(), 'session_001'
);
