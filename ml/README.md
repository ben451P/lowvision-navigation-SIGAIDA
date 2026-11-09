# Personal object recognition

Given several crops of the same object type, identify which crop shows the user's saved item—or return `None`.
The perception team supplies the crops. An optional mask marks the object's pixels so we can remove background clutter.

[Project home](../README.md) · [HTTP API](docs/http-api.md) · [Integration](docs/integration.md) · [Results](docs/results.md) · [Evaluations](docs/evaluation.md) · [Status](docs/status.md)

## How it works

1. **Enroll:** turn a few photos of an item into saved number vectors, called embeddings.
2. **Identify:** compare incoming crops with those saved vectors and their average, called a prototype.
3. **Accept or reject:** return the best crop's index if its similarity passes the item's threshold.

Enrollment saves examples; it does not retrain the image model. The trained-head experiment is separate.

## Set up

Run commands from the repository root. Use Python 3.10 or newer with compatible PyTorch wheels.
The existing development environment uses Python 3.14.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r ml/requirements.txt
```

The first use of an encoder downloads its weights from Hugging Face or timm. Inference chooses CUDA, Apple GPU, or CPU when available. CPU is sufficient for trying the interface; larger models need more memory and time.

## Run the HTTP API

```bash
.venv/bin/python -m pip install -r ml/requirements-api.txt
.venv/bin/python -m uvicorn ml.http_api:app --host 127.0.0.1 --port 8000 --workers 1
```

Open http://127.0.0.1:8000/docs to enroll items and send candidate crops. Models stay loaded between requests. See the [HTTP guide](docs/http-api.md) for curl/Python examples, settings, and response formats.

For public-data evaluations, install the extra dependencies and download their data:

```bash
.venv/bin/python -m pip install -r ml/requirements-eval.txt
bash ml/download_data.sh
```

The downloader fetches PODS enrollment/test-dense images and DreamBooth. Use `pods` or `dreambooth` as its argument to fetch just one. Existing files are reused.

## Try the prepared public demo

```bash
bash ml/download_data.sh pods
.venv/bin/python -m ml.prepare_demo_data
bash ml/data/demo/public_items/run_demo.sh mug
```

Use `bottle` or `shoe` instead, or omit `mug` to run all three. The pack contains 54 cropped photos with masks, separate enrollment and search examples, and an `answers.json` answer key. Each item has easy, harder, and absent-item tests. The threshold is the uncalibrated demo default, so the model may disagree with the answer key. Files are in `ml/data/demo/public_items/`.

## Try your own cropped photos

Use 3–5 different views for enrollment, and new photos for searching. Each candidate should already be cropped around one object of the requested category. Include examples where the saved item is absent.

```text
ml/data/demo/
  enroll/mug/       # enrollment photos
  candidates/       # several separate cup/mug crops from a search
```

```bash
.venv/bin/python -m ml.demo --db ml/data/demo/items.db enroll mug \
  --photos ml/data/demo/enroll/mug/*.jpg --category cup --threshold 0.6

.venv/bin/python -m ml.demo --db ml/data/demo/items.db identify mug \
  --candidates ml/data/demo/candidates/*.jpg
```

The first command saves the item. The second prints JSON containing:

- `index`: the matching candidate's zero-based position, or `null` when rejected.
- `file`: the selected filename, or `null`.
- `score` and `scores`: similarities for the best candidate and all candidates.
- `threshold`: the stored acceptance threshold.

Scores are **not probabilities**. The default threshold of `0.6` is a starting value, not a validated operating point. Calibrate it on separate crops with and without the item before drawing conclusions about reliability.

Add `--masks path1.png path2.png ...` to either command if masks are available. Supply one grayscale mask per crop, in the same order and at the same dimensions; values above 127 mark the object.

Use the same `--embedder` for enrollment and search. To change it, pass the option **before** `enroll` or `identify` and use a different database, then enroll again. Examples:

| Model name | Purpose |
|---|---|
| `dinov2-small+siglip-base@0.85` | Current experimental default; weights SigLIP at 85% |
| `siglip-base` | Simpler single-model comparison |
| `mobileclip-s0` | Smaller candidate for phone deployment; phone timing is unmeasured |
| `siglip2-so400m-512` | Larger model with stronger mask-crop results; no cloud service is deployed |

## Check the setup

```bash
.venv/bin/python -m ml.item_store
.venv/bin/python -m ml.personal_identifier
```

The first uses random vectors to check persistence and matching. The second uses DreamBooth photos to check enrollment, candidate selection, rejection, and track-cache reuse.

For the real team interface, see [Integration](docs/integration.md). For numbers and their limits, see [Results](docs/results.md).
