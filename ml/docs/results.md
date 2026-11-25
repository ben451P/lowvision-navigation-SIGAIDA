# Results and model choices

[Quick start](../README.md) · [Run evaluations](evaluation.md) · [Status](status.md)

These are exploratory project measurements, not a success rate for the finished app.
Saved JSON snapshots live in [`ml/results/`](../results/); new runs write to ignored `ml/outputs/`.

## Crop recognition

PODS contains 100 personal objects: 20 each of mugs, bottles, bags, shoes, and screwdrivers.
Enrollment uses 3 photos per object; testing uses 1,200 separate photos.
Here, **top-1** means picking the correct saved object among all 100.

| Encoder | Box crops | Masked crops |
|---|---:|---:|
| DINOv2-small | 63.7% | 72.8% |
| MobileCLIP-S0 | 73.2% | 74.1% |
| SigLIP-base | 83.8% | 87.2% |
| DINOv2-small + MobileCLIP-S0, equal weights | 75.1% | 80.0% |
| DINOv2-small + SigLIP-base, equal weights | 83.9% | 86.8% |
| SigLIP-Large, 384 px | 89.8% | 93.2% |
| SigLIP 2 SO400M, 512 px | 87.3% | 93.8% |

Sources: [smaller models](../results/mask_vs_box.json), [larger models](../results/mask_vs_box_large.json).
Each row uses the higher match to an item's prototype or individual saved examples.
Box and mask boundaries come from ground-truth annotations. Actual perception errors are not included.

**What this supports:** masks help; MobileCLIP is a useful smaller candidate; larger SigLIP models improve this benchmark. The larger models ran locally, so there are no cloud latency or deployment results. Both model size and resolution changed; their separate contributions were not measured.

## Which of five crops is mine?

This test groups separate PODS photos into five same-category candidates. When the user's item is present:

| Encoder, masked crops | Correct crop ranked first |
|---|---:|
| DINOv2-small | 66.2% |
| MobileCLIP-S0 | 77.7% |
| SigLIP-base | 84.8% |
| DINOv2-small + SigLIP-base, equal weights | 77.1% |

Source: [candidate selection](../results/identify_crops.json).
These are simulated candidate groups, not five detections from a single scene. The original run sampled different groups per row; the maintained evaluator now uses the same seeded groups for all rows.

An additional exploratory weight sweep favored 85% SigLIP / 15% DINOv2 and led to the current default. That sweep was not saved as a complete benchmark artifact or independently validated; its reported ~86% should not be treated as a confirmed improvement over SigLIP alone.

**Rejection remains weak.** Earlier notes called threshold acceptance on present sets “recall,” even if the winning crop was wrong. That is not correct-identification recall. The evaluator now reports both, and still needs a separate calibration set: its current threshold is chosen and evaluated on the same negative sets. Default API thresholds are placeholders.

## Fine-tuning user items

The same PODS enrollment photos were used for these separate training experiments. This table uses ground-truth box crops and closed-set top-1 among 100 objects.

| Method | Observed top-1 | Status |
|---|---:|---|
| Frozen DINOv2-small + SigLIP prototypes | 83.9% | Baseline |
| Train a small head on augmented photos, keep encoders frozen | 89.5% | Earlier terminal-run result; no saved head/complete JSON from that interrupted run |
| Partially fine-tune DINOv2-small | 83.2% | [Saved result](../results/finetune_pods_trained.json) |
| Fully fine-tune MobileNetV3-small | 75.0% | Same saved result |

Augmentation means making varied enrollment examples through cut-and-paste, rotation, lighting changes, blur, and partial covering. The trained head is promising but remains an experiment. It has not been connected to the item store, and improved closed-set accuracy does not establish improved absent-item rejection.

## Earlier experiments

| Test | Finding | Evidence |
|---|---|---|
| DreamBooth, 30 objects / 158 object-centric photos | DINOv2-small 97.5%; SigLIP-base 100% using mean prototypes | [DINOv2](../results/baseline_dinov2.json), [SigLIP](../results/baseline_siglip.json) |
| Synthetic photo degradations | Heavy Gaussian blur hurt most; simple brightness scaling hurt less | [Saved results](../results/degradations.json) |
| ORBIT-India clean-to-clutter video | Whole-frame accuracy 64.0% DINOv2-small, 73.0% SigLIP; MobileCLIP 67.9% | [Original](../results/orbit_india_results.json), [MobileCLIP](../results/orbit_india_results_mobileclip.json) |
| Personal YOLO detector from synthetic scenes | 30.3% of top-scoring detections named and overlapped the correct item | [Saved results](../results/yolo_pods.json) |

Those frame/localization experiments are historical context. Their code has been removed as perception now supplies crops. ORBIT-India is a different dataset/protocol from published Microsoft evaluations, so the percentages do not show parity with Find My Things. Gaussian blur and brightness changes also do not cover all real motion blur or low-light noise.
