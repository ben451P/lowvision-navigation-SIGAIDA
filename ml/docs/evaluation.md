# Run the evaluations

[Quick start](../README.md) · [Recorded results](results.md) · [Status](status.md)

Run everything from the repository root. Evaluations print tables and save JSON files in `ml/outputs/`. Existing recorded numbers are preserved separately in `ml/results/`.

## Setup and data

```bash
.venv/bin/python -m pip install -r ml/requirements-eval.txt
bash ml/download_data.sh
```

| Data | Used for | Local folder |
|---|---|---|
| [PODS](https://huggingface.co/datasets/chaenayo/PODS) | Model/mask comparisons, candidate selection, fine-tuning | `ml/data/pods/` |
| [DreamBooth](https://github.com/google/dreambooth) | Small baseline and stage smoke test | `ml/data/dreambooth/dataset/` |

PODS evaluations use `train` (300 enrollment images) and `test_dense` (1,200 test images with masks). The downloader fetches those parts only. DreamBooth is about 214 MB. Additional ORBIT-India data from earlier experiments may still be present locally; the maintained scripts do not need it.

## Commands

**Storage and stage checks**

```bash
.venv/bin/python -m ml.item_store
.venv/bin/python -m ml.personal_identifier
.venv/bin/python -m unittest discover -s ml/tests -v
```

The storage check needs no model. The stage check downloads DINOv2-small on first use and uses DreamBooth. Unit tests use a fake encoder and run without downloads. Install `ml/requirements-api.txt` to include the HTTP contract tests; otherwise those tests are skipped.

**Which candidate is the user's?**

```bash
.venv/bin/python -m ml.eval_identify_crops --k 5 --seed 0 \
  --backbones mobileclip-s0 siglip-base 'dinov2-small+siglip-base@0.85'
```

Output: `ml/outputs/identify_crops.json`. Reports correct ranking, separation of present/absent sets, and correct selection after applying a threshold. Cached embeddings avoid repeating model inference. The threshold currently uses the test negatives themselves; use this for exploration, not a final performance claim.

**Compare masks, models, and matching rules**

```bash
.venv/bin/python -m ml.eval_mask_vs_box --backbones mobileclip-s0 siglip-base

# Larger-model comparison; more memory and compute required.
.venv/bin/python -m ml.eval_mask_vs_box \
  --backbones siglip-large-384 siglip2-so400m-512 \
  --out ml/outputs/mask_vs_box_large.json
```

Outputs: `mask_vs_box.json` or the chosen `--out`. Reports top-1 among all 100 objects and among the 20 of the same category. AUC near 1 means better score separation; it is not an accuracy percentage. Timings include loading/preprocessing and are not phone/cloud latency measurements.

**Small object-centric baseline**

```bash
.venv/bin/python -m ml.eval_instance_retrieval \
  --backbones dinov2-small siglip-base --modes full center
```

Output: `ml/outputs/results.json`. Holds out each DreamBooth photo and matches it to the other photos. `proto@1` uses averaged references; `1-NN@1` uses the nearest individual photo; `within-class@1` restricts candidates to the same category.

**Fine-tuning experiments**

```bash
.venv/bin/python -m ml.finetune_pods --methods proto probe_raw probe_aug \
  --out ml/outputs/finetune_heads.json

.venv/bin/python -m ml.finetune_pods --methods mnv3_ft dino_ft \
  --out ml/outputs/finetune_models.json
```

`probe_raw` trains a scoring layer on enrollment embeddings; `probe_aug` adds varied copies of the enrollment photos. The other two methods fine-tune network weights. Training can take minutes or longer; CPU runs are slower. Results are saved after each completed method, but trained weights are not exported or installed in the API. The default test uses ground-truth box crops; optional `--boxes` evaluates supplied boxes too. Inspect `--help` for training controls.

## Before reporting new numbers

Keep enrollment, threshold calibration, and final testing separate. Include absent items and same-category look-alikes. Report correct matches and false accepts, the encoder/mask settings, and the number of independent objects/scenes. Changing the model, masks, number of candidates, or matching rule requires checking the threshold again.
