# Spatial team module and companion integration

The original team implementation is preserved from `origin/spatial` (`ee65a33`).
`BackProject` converts native camera pixels and measured axial depth into ARKit
camera coordinates; `CameraToWorld` accepts four row arrays. `database.cpp` provides
SQLite object insertion, position updates, and printing against `schema.sql`.

```bash
cmake -S spatial -B spatial/build
cmake --build spatial/build -j 4
ctest --test-dir spatial/build --output-on-failure
python3 -m integration.demo --replay
```

`spatial_companion` is a shared library called by `integration/spatial.py` using
Python's standard-library ctypes. It reuses the team's transformation and database
functions. No Python copy of the coordinate formula or substitute location store
is used. The original standalone `sigaida` executable is also built; it expects a
`sigaida.db` created from `schema.sql` in its working directory.

The companion creates its own schema automatically and adds `companion_sightings`
to associate one object row with a session + category/personal identity and an ARKit
monotonic timestamp. The team's `last_seen` remains Unix time. Reobservations update
coordinates and confidence instead of accumulating duplicate objects; writes are
transactional. Different sessions and personal identities do not share sightings.
Default companion storage is in-memory, with no assumption of cross-session relocalization.

Malformed row lengths, nonfinite inputs, nonpositive depth, and invalid focal lengths
are rejected. Native exceptions are converted to error returns at the C ABI boundary.
C ABI array pointers are internal and must have the lengths enforced by the Python adapter.
The supported companion targets are macOS and Linux; no spatial iOS binary is bundled.
