# SIGAIDA Blind Navigator — integrated demo

Integration branch: `codex/demo-integration`. Frontend, perception, hazard detection,
spatial mapping, and both generations of the ML team's work are preserved with merge commits.
Team branches track their fetched upstream commits; integration edits stay on this branch. Nothing has been pushed.

The demo uses an **iPhone interface with a local Mac companion**. The Mac runs the
team's C++ detector and Python recognition/hazard modules. Replay works now without
model downloads. The supplied 15-class ONNX model is now installed and verified for real inference; personal recognition still needs its separate encoder.

## Try it now: no model files required

From the repository root, build the spatial team’s native adapter once (CMake, a C++ compiler, and SQLite development headers are required):

```bash
cmake -S spatial -B spatial/build
cmake --build spatial/build -j 4
python3 -m integration.demo --replay
```

This runs five synthetic scenarios through the actual hazard, localization and
session-memory code: searching, target left, target ahead, chair hazard, and a
recent sighting. Every output says **Replay**. This does not test detection accuracy.

For the iPhone interface (or iPhone simulator):

```bash
python3 -m integration.server --replay --host 0.0.0.0
open LowVisionApplication/ios/BlindNavigator.xcodeproj
```

1. Run the **BlindNavigator** scheme. For a real iPhone, select your signing team
   and enable Developer Mode. No signing changes are committed.
2. Put the Mac and phone on the same trusted Wi-Fi. Enter `http://<Mac-Wi-Fi-IP>:8765`
   and the pairing token printed by the server. In the simulator use
   `http://127.0.0.1:8765`. A Mac `.local` hostname also works.
3. Enable **Companion replay (camera off)**. Keep the target `water bottle`.
4. Tap **Start finding**, then **Next pipeline replay step**. Speech and hazard/target
   feedback use results from the companion. Stop before changing modes or targets.

The original **Demo mode** remains a separate, offline scripted UI demonstration.
Companion replay takes precedence when enabled. Neither replay mode uses the camera.

## Real model: simulator check and live iPhone demo

The supplied ONNX + manifest have been installed under `perception/models/`, with
original files preserved. This is the validated **15-class** export. To install the
same handoff on another checkout, keep both files together and run:

```bash
python3 -m integration.model_assets /path/to/yoloe-26n-seg.onnx
```

The installer verifies the manifest/hash and refuses to overwrite a different model.
The companion also checks provenance and the loaded vocabulary on every startup.

After starting the live companion below, run the Xcode app, enter its URL/token,
and tap **Test real model on sample photo**. This works in the simulator and runs
actual inference on the repository sample without requesting a camera. It should
report **Sample photo: person detected ahead, distance unavailable**. It is separate
from both scripted demo and synthetic pipeline replay.


Build the existing detector with OpenCV and ONNX Runtime installed (this Mac already
has both; other machines can follow `perception/README.md`):

```bash
cmake -S perception -B perception/build -DCMAKE_BUILD_TYPE=Release
cmake --build perception/build -j 4
python3 -m integration.server --model perception/models/yoloe-26n-seg.onnx --host 0.0.0.0
```

Turn **both** demo switches off. Keep the phone upright in portrait orientation.
Start finding and allow camera/local-network access. Choose `person`, `chair`, or
`table` for the supplied model (change the default `water bottle` target for live use).
Its full vocabulary is: person, chair, table, door, towel, backpack, stairs, curb,
pole, bicycle, car, crosswalk, trash can, traffic cone, elevator.

Both known 15-class and 23-class exports are supported with exact metadata checking.
The worker advertises only the vocabulary of the loaded model and keeps the ONNX
session loaded between frames. Water bottles, keys, wallets, phones, mugs, eyeglasses,
shoes and umbrellas require the newer 23-class export.
It refuses missing or incompatible models; it never silently substitutes replay.

Images and depth are sent to the paired Mac over local HTTP. Use a trusted demo
network; the token pairs the client but HTTP is not encrypted. Temporary frame files
are removed after inference. No cloud service is used. The companion processes one
request at a time; this is a single-user demo.

On phones without reliable scene depth, the app gives visual direction and reports
**distance unavailable**. It does not invent metric distances from box size. Hazards
without depth retain the team's explicitly approximate proximity heuristic. Nearby
in-path hazards override target guidance. `table` is mapped to the hazard team's
`dining table` label. A sighting is not a declaration of arrival or a safe route.

For a Mac-only real-image demonstration:

```bash
python3 -m integration.demo --model perception/models/yoloe-26n-seg.onnx \
  --image perception/assets/original.png --target person
```

## Personal-item enrollment and matching

The companion integrates the latest `personal_recognition/sigaida_personal` encoder,
SQLite item store, crop function, and positive/negative matching logic. The earlier
`ml/` prototype and HTTP API remain available for the team's experiments.

Install the optional recognition dependencies in a virtual environment, then enable it:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r integration/requirements-personal.txt
.venv/bin/python -m integration.server --model perception/models/yoloe-26n-seg.onnx \
  --personal-db personal_items.db --embedder mobileclip2-s0 --host 0.0.0.0
```

The encoder may download public weights on first initialization; prepare its cache
before the demo. In the app, set a category supported by the loaded detector (e.g.
`backpack`) and a personal name (e.g. `my backpack`). Start live mode, show exactly one object of that category, and tap
**Save enrollment view**. Repeat for 3–5 different views. Search subsequently with
the same personal name. An unrecognized personal item does **not** fall back to
claiming that any object in that category belongs to the user. Existing matching
thresholds are experimental. Changing the encoder requires re-enrollment.

## Model availability and remaining assets

| Section blocked | Required handoff | Destination / configuration |
|---|---|---|
| Live C++ perception and live iPhone guidance | **15-class model supplied, installed and validated.** The newer 23-class export is optional for the additional household-item categories | `perception/models/yoloe-26n-seg.onnx` plus its `.manifest.json`, or pass another path with `--model` |
| Personal-item recognition | Confirm the chosen encoder and exact checkpoint/preprocessing revision. The integrated default is **MobileCLIP2-S0 / dfndr2b**, not the earlier MobileCLIP-S0 experiment. Supply any custom weights, or pre-download the named public weights; provide example enrollment and held-out images | Encoder cache on the Mac; `--embedder mobileclip2-s0` (or the supported agreed model) and a fresh `--personal-db` |
| Spatial mapping | Available and integrated from `origin/spatial` | Team C++ back-projection, world transform, SQLite schema and insert/update functions run through `spatial_companion`; build commands above |
| Entirely on-device iPhone inference | iOS-compatible inference libraries/model packaging and exported mobile personal encoder | Not part of this Mac-assisted demo; the existing C++ iOS bridge is retained as a future on-device seam |

Deployment requires the ONNX file and matching manifest. The known 15-class and
23-class vocabularies are accepted; arbitrary or reordered labels are rejected.
Weights remain local and Git-ignored. See [model validation](integration/MODEL_VALIDATION.md).

## Validation and limits

See [integration validation and contract](integration/README.md) for test commands,
coordinate conventions, expected demo behavior, and remaining device checks.
This is a supervised research prototype, not an independently validated navigation aid.
