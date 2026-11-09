# Recognition over HTTP

[Quick start](../README.md) · [Integration](integration.md) · [Results](results.md)

The FastAPI service lets C++, phone, and Python clients send already-cropped images and receive JSON. It loads the encoder once at startup and serializes recognition/database operations on a dedicated worker. This is a single-user prototype; each deployment uses one item database.

## Start the service

Run from the repository root:

```bash
.venv/bin/python -m pip install -r ml/requirements-api.txt
.venv/bin/python -m uvicorn ml.http_api:app --host 127.0.0.1 --port 8000 --workers 1
```

The first startup downloads model weights if needed. Open **http://127.0.0.1:8000/docs** for interactive requests. The schema is at `/openapi.json`; `/health` reports ready after the model loads. Keep one server worker to avoid loading multiple copies of the models.

By default the service uses `dinov2-small+siglip-base@0.85`, automatic device selection, and `ml/data/http/items.db`. Configure it before startup with `RECOGNITION_EMBEDDER`, `RECOGNITION_DEVICE` (`cpu`, `mps`, or `cuda`), and `RECOGNITION_DB`. Use a separate database or explicitly re-enroll when changing encoders. Existing `ml.demo` databases with the same encoder can be reused.

This command listens on this computer only. For a trusted local-network demo, bind to `0.0.0.0` and use the server computer's address in the client. Authentication, user accounts, and public hosting are not included.

## Endpoints

| Method and path | Purpose |
|---|---|
| `GET /health` | Ready status, encoder, and device |
| `GET /items` | Saved items and metadata |
| `GET /items/{label}` | Category, threshold, size, encoder, and number of saved examples |
| `POST /items` | Enroll a new label; returns `201` |
| `PUT /items/{label}` | Explicitly replace enrollment, or create it if absent |
| `POST /items/{label}/identify` | Select a candidate index, or return `null` |
| `POST /items/{label}/confirm` | Add a verified sighting if it passes the similarity guard |
| `DELETE /items/{label}` | Remove the item and its embeddings; returns `204` |

Labels can contain spaces but not `/`; URL-encode them in paths. A duplicate `POST /items` returns `409` instead of silently replacing saved examples.

## Image requests

Use **multipart/form-data**, not JSON or file paths. Repeat the `crops` field for each JPEG/PNG candidate in the intended order. Optional `masks` fields must have the same count and order, and each mask must match its crop's dimensions. Mask pixels above 127 mark the object. Omit masks entirely if unavailable.

Enrollment also accepts `label`, optional `category`, `real_size_cm` (positive), and `threshold` (-1 to 1). Re-enrollment uses the same fields except the label is in the URL. The default threshold is `0.6`, an uncalibrated starting point.

Limits: 32 crops per batch, 8 MiB per file, 32 MiB of crop/mask bytes combined, and 16 million pixels per image. Uploads are decoded in memory and discarded after the request; the store saves embeddings, not image files.

## Try the prepared mug demo

Prepare the [public demo pack](../README.md#try-the-prepared-public-demo) first, then use these commands in another terminal while the service runs:

```bash
curl --fail-with-body http://127.0.0.1:8000/items \
  -F label=mug -F category=mug -F threshold=0.6 \
  -F crops=@ml/data/demo/public_items/mug/enroll/photos/view_01.jpg \
  -F crops=@ml/data/demo/public_items/mug/enroll/photos/view_02.jpg \
  -F crops=@ml/data/demo/public_items/mug/enroll/photos/view_03.jpg \
  -F masks=@ml/data/demo/public_items/mug/enroll/masks/view_01.png \
  -F masks=@ml/data/demo/public_items/mug/enroll/masks/view_02.png \
  -F masks=@ml/data/demo/public_items/mug/enroll/masks/view_03.png

curl --fail-with-body http://127.0.0.1:8000/items/mug/identify \
  -F crops=@ml/data/demo/public_items/mug/present_easy/photos/candidate_01.jpg \
  -F crops=@ml/data/demo/public_items/mug/present_easy/photos/candidate_02.jpg \
  -F crops=@ml/data/demo/public_items/mug/present_easy/photos/candidate_03.jpg \
  -F crops=@ml/data/demo/public_items/mug/present_easy/photos/candidate_04.jpg \
  -F crops=@ml/data/demo/public_items/mug/present_easy/photos/candidate_05.jpg
```

The search example omits masks for brevity; include them the same way as enrollment if available. The correct candidate is index `2`. The response has this shape:

```json
{
  "label": "mug",
  "index": 2,
  "score": 0.91,
  "scores": [0.52, 0.61, 0.91, 0.76, 0.54],
  "threshold": 0.6,
  "real_size_cm": null
}
```

Values above are illustrative. `index` counts from zero and preserves upload order. If rejected, `index` is `null`; the scores still describe the best candidate. An empty batch also returns `null` with an empty score list. Keep original detection IDs/boxes on the perception side and map the returned index back to them. Scores are similarities, not probabilities.

For Python clients, `httpx` is included with the API dependencies:

```python
from contextlib import ExitStack
import httpx

with ExitStack() as stack:
    files = [("crops", ("crop.jpg", stack.enter_context(open(p, "rb")), "image/jpeg"))
             for p in candidate_paths]
    response = httpx.post("http://127.0.0.1:8000/items/mug/identify",
                          files=files, timeout=120)
    response.raise_for_status()
    result = response.json()
```

Only call `/confirm` for a verified sighting: upload one `crop` and an optional `mask` (singular field names). `added: false` is a normal guard rejection. HTTP identification recomputes crops every request; detector track IDs are not cached by this transport.

Errors use JSON `detail`: `400` unreadable image, `404` unknown item, `409` duplicate label/encoder mismatch, `413` image limits, `415` unsupported format, and `422` invalid fields or masks. Runtime recognition failures remain server errors. A high score can still be a wrong match, especially when the item is absent.

## Tests

```bash
.venv/bin/python -m unittest discover -s ml/tests -v
```

HTTP tests use a fake encoder with real SQLite and multipart uploads. They exercise ordering, rejection, masks, validation, persistence, replacement/deletion, encoder mismatch, and concurrent requests without model downloads.
