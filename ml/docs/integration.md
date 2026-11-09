# Connect perception to recognition

[Quick start](../README.md) · [HTTP API](http-api.md) · [Results](results.md) · [Status](status.md)

Our stage answers one question: **which of these candidate crops is the user's saved item?**

C++ and phone clients can use the [FastAPI HTTP service](http-api.md): send a batch of cropped JPEG/PNG images and receive a matching index or `null`. Python code in the same process can call the class below directly. Both paths use the same recognizer and item-store format.

## Hand-off

| Perception/caller provides | Recognition returns |
|---|---|
| Crops of one requested category, as RGB PIL images | The selected crop's index, or `None` |
| Optional grayscale masks, aligned with each crop | Similarity for each candidate and the acceptance threshold |
| Optional track IDs in the same order | The saved item's real size, if provided at enrollment |

The caller filters the category and keeps the original boxes and track IDs. It uses the returned index to select the matching detection for distance estimation and guidance. Detector confidence and boxes are not arguments to the recognition API.

## Python example

```python
from PIL import Image
from ml.personal_identifier import PersonalIdentifier

identifier = PersonalIdentifier("ml/data/items.db")

# Once: several cropped views of the user's mug.
enrollment = [Image.open(p).convert("RGB") for p in mug_photo_paths]
identifier.enroll("my mug", enrollment, category="cup", threshold=0.6,
                  real_size_cm=9.5)

# Later: crops supplied by perception, already filtered to cups.
result = identifier.identify("my mug", candidate_crops,
                             masks=candidate_masks)  # or omit masks
if result["index"] is not None:
    detection = original_detections[result["index"]]
    # Pass that detection to distance estimation and guidance.
```

All masks must match the corresponding crop's size. Omit `masks`, or use `None` for individual unavailable masks. Return value `score` is a similarity, not a probability. An empty candidate list returns `None`.

## Stored items

`item_store.py` uses two SQLite tables:

- **Items:** label, detector category, threshold, real size, encoder name, last-seen place/time.
- **Embeddings:** saved normalized vectors and whether they came from enrollment or a confirmed sighting.

The prototype is computed from saved vectors when an item is loaded. The matcher uses the higher similarity to the prototype or an individual example. `category_for(label)` returns the category to request from perception.

Call `confirm(label, crop, mask)` only after a sighting has been verified. It may add the example if it is sufficiently similar to existing ones, replacing a redundant example once the update limit is reached. This guard reduces accidental updates; it does not establish that a sighting is correct. Last-seen fields can be updated through `store.set_last_seen()`; no mapping system is connected yet.

## Integration limits

- Keep each user's database separate. Changing the encoder or ensemble weights requires re-embedding/re-enrolling that user's items. Phone and cloud encoders produce different vectors and need separate enrollment records.
- Optional `track_ids` reuse the first cached embedding for that ID. The cache currently has no expiry or refresh policy. Omit IDs while testing changing views or reused track numbers.
- The threshold is stored per item, but automatic calibration is not implemented. Use separate positive and negative examples to select and evaluate it.
- Multi-frame voting, blur filtering, and a trained scoring head still need integration. HTTP transport exists; actual perception-team and phone/cloud deployment tests are pending.
