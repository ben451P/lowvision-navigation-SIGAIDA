# Personalized Object Recognition (ML team)

Tells the user's own item apart from other objects, on top of the vision team's detector.

```
camera frame -> [vision team] YOLOE-26n finds "keys" boxes -> [ML team] embed each box, compare to the
user's saved keys -> "your keys, left, close" -> [iOS team] vibration + voice
```

## Setup

```bash
cd lowvision-navigation-SIGAIDA
python3 -m venv .venv
.venv/bin/pip install -r personal_recognition/requirements.txt
```

The first run downloads model weights (about 300 MB) into `personal_recognition/models/` and the Hugging Face cache.

## Demo

```bash
cd personal_recognition
../.venv/bin/python demo.py enroll --name "my keys" --category keys --source 0 --seconds 6   # hold keys up to webcam
../.venv/bin/python demo.py find --name "my keys" --source 0 --show --speak                 # y = yes mine, n = not mine
../.venv/bin/python demo.py correct --name "my keys" --source someone_elses_keys.mp4 --not-mine
../.venv/bin/python demo.py list
```

`--source` takes a webcam index, a video file, an image, or a folder of images. `find --events out.jsonl`
writes one JSON line per frame in the hand-off format for the iOS team:

```json
{"frame": 12, "item": "my keys", "found": true, "match_confidence": 0.86, "box_xyxy": [61, 70, 152, 141],
 "direction": "center", "proximity": "near", "haptic_intensity": 0.91, "box_source": "detector"}
```

Reproducible presentation demo on ORBIT clips (no camera needed):

```bash
bash run_demo_orbit.sh ~/Downloads/validation
```

## Benchmark

```bash
../.venv/bin/python eval_orbit.py --orbit ~/Downloads/validation \
    --annotations ../../ORBIT-Dataset/data/orbit_extra_annotations.zip
../.venv/bin/python make_charts.py
```

Writes `results/orbit_eval.json` and three charts. See `REPORT.md` for the findings.

## Files

| File | What it does |
|---|---|
| `sigaida_personal/embedders.py` | MobileCLIP2-S0, DINOv2-small/base, SigLIP-base behind one interface |
| `sigaida_personal/store.py` | SQLite store: one row per item, several views per item, "not mine" lookalikes, sightings |
| `sigaida_personal/matcher.py` | Match scoring, direction (left/center/right), proximity, vibration strength, smoothing |
| `demo.py` | Enroll / find / correct / list, on webcam, video, or image folders |
| `eval_orbit.py` | ORBIT benchmark: which-of-my-things, mine-vs-lookalike, corrections, camera problems |
| `run_demo_orbit.sh` | Scripted demo on ORBIT clips |
| `make_charts.py` | Presentation charts |
