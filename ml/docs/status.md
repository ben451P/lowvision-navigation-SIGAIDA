# Project status

[Quick start](../README.md) · [Results](results.md) · [Integration](integration.md)

We have a Python research prototype with a working enrollment, storage, and candidate-matching interface. It has not yet been validated as a connected phone navigation system.

## Built and tested

- Enrollment from several cropped photos, saved in SQLite and reused later.
- FastAPI transport for enrollment, identification, confirmed updates, item listing/replacement/deletion, and health checks.
- Selection among candidate crops, with rejection below a stored threshold.
- Optional background masking and reuse of embeddings by track ID.
- Confirmed-example updates with a similarity guard.
- Comparisons of DINOv2, SigLIP, MobileCLIP, larger encoders, masks, and matching rules.
- Experiments with a trained head, a small CNN, partial DINOv2 fine-tuning, and a personal detector.

Andrew's storage proposal is reflected in `item_store.py` and the perception hand-off in `personal_identifier.py`. Earlier localization experiments have been retired; their findings remain in the results notes.

## Next, in order

1. **Connect one real perception output.** Agree on crop/mask format, category filtering, and how the returned index maps to their detection.
2. **Collect team examples.** Start with 5–8 items, 5 enrollment views per item, and separate search crops including same-category look-alikes and absent-item cases. Keep full-resolution crops.
3. **Calibrate rejection.** Pick per-item thresholds on a calibration set; measure correct selections and false accepts on a separate test set. This is our weakest capability.
4. **Integrate the trained head.** The augmentation experiment improved closed-set recognition; confirm whether it also improves rejection before replacing the current matcher.
5. **Handle video.** Add blur checks, track-cache refresh/expiry, and agreement across frames.
6. **Choose deployment.** Measure export, device speed, network delay, and memory on the actual phone/cloud setup. Cloud models have only been evaluated locally so far.

Commit and share the reviewed code before other teams build on it. No commit or deployment is performed by the documentation cleanup.

## File map

| Files | Role |
|---|---|
| `personal_identifier.py`, `item_store.py` | Current stage API and persistence |
| `http_api.py`, `requirements-api.txt` | FastAPI service and optional server/client dependencies |
| `embeddings.py`, `images.py` | Encoder loading and image preparation |
| `demo.py` | Photo-based demo using supplied crops |
| `prepare_demo_data.py` | Prepares a small PODS demo pack, answer key, and runner |
| `pods.py`, `metrics.py` | Evaluation data loading and metrics |
| `eval_identify_crops.py`, `eval_mask_vs_box.py` | Candidate-selection and crop/model comparisons |
| `eval_instance_retrieval.py` | Small object-centric baseline |
| `finetune_pods.py` | Training experiments; not used by the stage |
| `results/` | Saved historical measurements, kept with the source |
| `reference/prototype-week2b.ipynb` | Andrew's original notebook; private photo paths are unavailable |
| `data/`, `outputs/` | Ignored local data, caches, databases, and new run outputs |
