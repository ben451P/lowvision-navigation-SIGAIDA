# Week 2b — Hazard Detection / Model Evaluation

**SIGAIDA Blind Navigator · Caden and Akshay**  
**Prepared:** October 5, 2026 · **For tomorrow's meeting:** Tuesday, October 6, 2026  
**Local feature branch:** `hazard-detection/main`

This is a separate local handoff for our Week 2b work. It follows the **Weekly Tasks**, **Description**, **Arch**, **Team Compositions**, and **Documentation** tabs in the [SIGAIDA project document](https://docs.google.com/document/d/1x9dq6CDGa8zLRoPmHi6Z-89IfrgJ4jjhBh1WBJR0trI/edit). The project is a semester prototype for finding household items and providing navigation feedback. Our contribution is a small obstacle-candidate detector and an evaluation workflow that can later consume the perception team's detections and the navigation team's depth information.

## 1. What Week 2b requires

The project's Week 2b section assigns our team these three tasks:

- Pick a small, realistic set of hazards for this semester.
- Find and test an existing detector or baseline on sample images.
- Find 2–3 datasets that could support fine-tuning or training.

The shared requirements also apply: one runnable prototype in a feature branch named `<team_name>/main`, a plain-English explanation of inputs and outputs, and readiness to demonstrate it at the next meeting. The local branch uses `hazard-detection` as the team slug. A local Git snapshot contains the handoff, runnable code, and recorded results. It has not been published to the shared GitHub repository.

The completed experiment and verification details are recorded below. Any remaining team handoff is explicitly listed in the final checklist.

## 2. Proposed semester hazard scope

Use **three obstacle categories** for the first semester prototype. These are proposed engineering choices for our team, rather than decisions already approved by the whole project.

1. **Chair obstacles.** Detect chairs that could obstruct movement toward a household item. Initial detector label: `chair` (YOLO class 56). Test upright chairs, partial chair views, and chairs against cluttered backgrounds. Thin chair legs and partial visibility are likely failure cases.
2. **Large furniture obstacles.** Detect couches and dining tables that could occupy the space between a user and an item. Initial labels: `couch` (57) and `dining table` (60). Detecting the whole object does not identify every protruding edge or prove that the walking route intersects it.
3. **Portable bag obstacles.** Detect backpacks and suitcases that could become floor clutter. Initial labels: `backpack` (24) and `suitcase` (28). A carried backpack or a bag on a table is still a bag detection; identifying floor contact and path obstruction needs geometry or additional labels.

The [canonical COCO label mapping](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/coco.yaml) contains those five classes. These are contiguous **YOLO class IDs**, which differ from the original COCO JSON category IDs.

**Tomorrow's output is an obstacle candidate, with an image location.** A class label alone is insufficient to trigger a navigation warning. RGB boxes cannot establish distance in meters, floor contact, collision probability, or a safe route. The prototype leaves distance unknown and provides a clearly labeled image-region proxy for debugging.

Stairs/drop-offs, cords, spills, rugs, transparent surfaces, and arbitrary small clutter are outside this baseline's supported categories. Stock COCO detection has no corresponding general classes. A future stairs or floor-geometry experiment would require separate data and evaluation; it is not included in tomorrow's completed scope.

## 3. Existing baseline and runnable prototype

**Chosen baseline: COCO-pretrained YOLO11n (`yolo11n.pt`).** It detects 80 object classes, including our five target labels, and its nano variant has approximately 2.6 million parameters. It provides a straightforward Python starting point and an ONNX export path for eventual C++ integration. This choice prioritizes getting one existing detector working before training a new one. [Official YOLO11 documentation](https://docs.ultralytics.com/models/yolo11), [ONNX integration](https://docs.ultralytics.com/integrations/onnx)

The supporting implementation is in [`week2b/`](week2b/). It prepares an annotated sample set, runs the detector, maps relevant detections into the three categories, and saves annotated images, structured predictions, and evaluation results.

Settings for the recorded run:

- CPU inference, four PyTorch threads, one image at a time.
- Fixed 640 × 640 model input with `rect=False`; input resizing/padding is handled by Ultralytics.
- Confidence threshold 0.25; detector NMS IoU threshold 0.70.
- Object-evaluation matching threshold IoU 0.50. This is distinct from NMS.
- One excluded cold initialization call, then five warmup calls and three measured calls per sample. Effective thread counts are checked after initialization and during measurement.

Only one model is needed for Week 2b. Comparing alternative models, training custom weights, exporting to ONNX, and measuring phone performance are later work. They are not claimed as completed here. Ultralytics offers [AGPL-3.0 and Enterprise licensing](https://www.ultralytics.com/license); retain notices and resolve licensing before distributing an application.

## 4. Sample-image test and measured results

### Sample selection and evaluation meaning

The experiment uses [COCO128](https://docs.ultralytics.com/datasets/detect/coco128), a compact subset of COCO's training images. Select the first two available annotated images per target class by sorted filename, take their deduplicated union, and add four images with no annotated target class. Selection uses ground-truth labels, never model predictions. All relevant boxes in each selected image are evaluated, including boxes beyond the class that caused selection.

The manifest records image IDs, original annotations, dimensions, selection reasons, and checksums. Missing-label images are excluded from this strict annotated experiment. A target-class-negative control means no supplied annotation for these five classes; it does not mean a scene is hazard-free.

**This is an integration smoke test, not a held-out household benchmark.** COCO128 comes from COCO training data, which overlaps the detector's pretraining corpus. The images also include scenes unlike a phone camera in a household. The measured precision and recall describe selected object detections, not the correctness of hazard warnings or generalization to a new home.

### Actual results

The final run completed on **October 5, 2026** on this machine: Windows 11, **Intel Core i7-14700K**, 20 physical cores/28 logical processors, **four effective PyTorch threads**. Versions: Python 3.12.4, PyTorch 2.14.1+cpu, Ultralytics 8.3.246, OpenCV 5.0.0, and NumPy 2.5.2. Full settings and checksums are in [`metrics.json`](week2b/outputs/metrics.json).

- **12 unique images:** eight with target-class annotations and four target-class-negative controls.
- **21 annotated target objects; 19 predicted target objects.**
- **TP = 13; FP = 6; FN = 8.**
- **Precision = 68.42%; recall = 61.90%; F1 = 65.00%.**
- All four class-negative controls produced zero target-class predictions. They include food/wildlife scenes, so they provide only a weak negative-control check for the intended indoor setting.

Per-class results at the fixed threshold:

- **Backpack:** TP 2, FP 0, FN 2; precision 100.00%, recall 50.00%.
- **Suitcase:** TP 4, FP 2, FN 0; precision 66.67%, recall 100.00%.
- **Chair:** TP 2, FP 1, FN 4; precision 66.67%, recall 33.33%.
- **Couch:** TP 2, FP 2, FN 1; precision 50.00%, recall 66.67%.
- **Dining table:** TP 3, FP 1, FN 1; precision 75.00%, recall 75.00%.

Latency over **36 measured calls**, excluding cold initialization and warmup:

- **Model inference:** median **26.51 ms**, p95 **28.87 ms**.
- **Detection-and-mapping pipeline:** median **28.41 ms**, p95 **30.68 ms**.

The [inspected contact sheet](week2b/outputs/contact_sheet.jpg) shows predictions in green and ground-truth boxes in orange. Useful demo examples:

- [Image 000000000113](week2b/outputs/annotated/000000000113.jpg): two chairs and a dining table matched all three target annotations; TP 3, FP 0, FN 0.
- [Image 000000000110](week2b/outputs/annotated/000000000110.jpg): a crowded restaurant scene produced TP 2, FP 2, FN 5. This illustrates partial/occluded furniture detection failures without claiming a measured cause.
- [Image 000000000260](week2b/outputs/annotated/000000000260.jpg): three luggage objects matched, with two extra unmatched suitcase predictions; TP 3, FP 2, FN 0.
- [Image 000000000384](week2b/outputs/annotated/000000000384.jpg): the couch matched once and one extra couch box was unmatched; TP 1, FP 1, FN 0.

**Interpretation:** the pipeline is runnable and exposes its failures. Chair and backpack misses are visible even on this small overlapping sample set. These numbers do not justify navigation warnings, establish an independent household accuracy estimate, or establish that the baseline is sufficient for the semester's final system.

### How detections are scored

Process predictions in descending confidence order. Match each prediction to at most one unmatched ground-truth box of the **same object class**, requiring IoU ≥ 0.50. A match is a true positive (TP); an unmatched prediction is a false positive (FP); an unmatched annotated box is a false negative (FN). This prevents duplicate detections from receiving credit for the same object.

- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2 × precision × recall / (precision + recall).

Report counts alongside rates. The prototype does not calculate mAP or claim a standard COCO benchmark score. COCO128's text annotations do not preserve `iscrowd` metadata, so crowded/overlapping objects can create scoring ambiguity. Inspect representative misses and false positives visually.

### Latency boundaries

Measure median and p95 latency after warmup. Record the detector's reported model inference time separately from wall-clock detection-and-mapping time, which includes preprocessing, prediction, postprocessing, and candidate mapping. Images are already loaded for timing; disk reads, drawing, and writing artifacts are excluded. These measurements are local desktop CPU results, not camera-to-haptic latency or iPhone performance.

## 5. Dataset shortlist for fine-tuning or training

### A. Open Images V7 — primary broader fine-tuning candidate

[Official downloads](https://storage.googleapis.com/openimages/web/download_v7.html) · [Boxable classes](https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv) · [Dataset facts and terms](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)

**Relevant labels:** Chair, Table, Coffee table, Couch, Backpack, and Box, with Footwear, Toy, and Stairs available for separately scoped extensions. Bounding boxes use normalized coordinates and include occluded/truncated/group flags. Official tooling supports class-filtered subsets, avoiding a full dataset download.

**Recommended use:** curate a small indoor subset for furniture and bag fine-tuning, then supplement it with project-camera images. Explicitly map Open Images labels to our categories; `Table` is broader than COCO's `dining table`.

**Limitations:** web imagery varies widely, labels can be incomplete, and there is no ground truth for walking-path obstruction or distance. Treat unlabeled classes as unknown during negative mining. A Stairs box does not encode a drop-off or stair direction. Annotations are CC BY 4.0; images are listed as CC BY 2.0 with individual verification requested. Preserve image attribution and annotation flags.

### B. COCO 2017 — baseline reference and training fallback

[Official downloads](https://cocodataset.org/#download) · [Annotation format](https://cocodataset.org/#format-data) · [Terms](https://cocodataset.org/#termsofuse)

**Relevant labels:** chair, couch, dining table, backpack, suitcase, and other common household objects. The full dataset has roughly 118,000 training images and 5,000 validation images. Original instance JSON provides category IDs, `[x, y, width, height]` boxes, segmentation, and crowd flags.

**Recommended use:** establish a familiar annotation pipeline and use targeted training subsets when our five initial categories are enough. Tomorrow's COCO128 samples are only a lightweight demonstration. Do not train or tune thresholds on the same images used to report later evaluation results.

**Limitations:** no depth or path-danger labels; stock detection lacks stairs, generic boxes, and arbitrary clutter categories. Annotations are CC BY 4.0; image rights depend on the source image/Flickr terms. Keep original IDs and license metadata when obtaining subsets.

### C. NYU Depth V2 — optional indoor geometry/depth dataset

[Official dataset and download](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)

**Available data:** 1,449 densely labeled RGB-depth image pairs from indoor scenes, class and instance masks, and depth measured in meters. The labeled MATLAB download is approximately 2.8 GB; the much larger raw-video archive is unnecessary for this stage.

**Recommended use:** study how furniture detections could be combined with aligned depth, and evaluate future distance estimates. Derive boxes from instance masks only if detector training is needed; retrieve exact label names from the dataset's category metadata. Keep sensor depth distinct from processed/inpainted depth.

**Limitations:** Kinect images differ from the project's phone camera; danger and path obstruction are not labeled. Data conversion is needed for YOLO training. A clear reusable-data license was not verified on the official page, so this is a research candidate pending terms verification before redistribution.

**Dataset decision:** Open Images and COCO are the two immediate detector-training candidates. NYU is the third candidate for the depth component. Finding suitable sources satisfies this week's dataset task; full downloads and model training are not required tomorrow.

## 6. Plain-English inputs, outputs, and integration

**Inputs now:** RGB image files; a pretrained model; explicit thresholds; and, for the annotated experiment, a manifest containing known object boxes. The prototype does not require a live iOS camera, a spatial map, a personalized-object embedding, or ARKit depth.

**Processing now:** detect objects; retain our five relevant classes; assign a candidate category; describe the box's image location; optionally flag its overlap with a lower-center attention rectangle; evaluate detections where labels exist.

**Outputs now:** annotated JPEGs, JSON detections/candidates, per-image and per-class TP/FP/FN counts, precision/recall/F1, and latency summaries. Each candidate includes the source object class, confidence, original-image bounding box, normalized coordinates, and left/center/right image direction. Distance remains `null`.

For example, a simplified actual output for image `000000000113` is:

```json
{
  "class_id": 60,
  "coco_class": "dining table",
  "candidate_category": "large_furniture",
  "confidence": 0.875624,
  "bbox_xyxy_px": [24.528397, 387.991302, 414.780212, 639.167847],
  "image_direction": "center",
  "distance_m": null,
  "distance_status": "unknown_no_metric_depth"
}
```

The complete candidate also contains normalized coordinates and the explicit attention-proxy description in [`predictions.json`](week2b/outputs/predictions.json).

Coordinates use the original image's top-left origin, x increasing rightward and y downward. Pixel boxes use `[x1, y1, x2, y2]`; normalized coordinates divide by image width/height. Direction is based on the horizontal center falling in the left, middle, or right third of the image. Confidence is the detector's score, not a probability of danger. Image IDs identify samples; they are not persistent tracked-object IDs or world coordinates.

The debugging attention region spans x = 0.25–0.75 and y = 0.55–1.00 of the image. Box overlap is an image-plane heuristic. It does not establish a physical corridor, floor contact, proximity, or an appropriate warning. No haptic command is issued by this prototype.

**Perception handoff:** reuse its class, confidence, frame ID/timestamp, image dimensions, and boxes rather than running a redundant detector in the integrated app. Agree on class IDs, coordinate format, and camera orientation.

**Navigation handoff:** later accept synchronized, aligned depth and pose, then return distance in meters with a validity flag. Validate foreground depth sampling and coordinate conversion before treating distance as known.

**Accessibility handoff:** provide a structured candidate/validated-obstacle event for the iOS team to turn into feedback. Warning thresholds, persistence, cooldown, and haptic patterns need their own evaluation; they are outside today's still-image output.

## 7. Reproduce and demonstrate tomorrow

### Run on this machine

The local virtual environment and downloaded assets are already prepared. In PowerShell:

```powershell
Set-Location 'C:\Users\caden\Documents\ChatGPT\SIGAIDA'
.\.venv\Scripts\python.exe week2b\evaluate.py --prepare --include-all
```

`--prepare` downloads any missing sample archive or default model, verifies the model checksum, and regenerates the deterministic manifest. Subsequent runs use the local assets. Inference runs locally. The command writes the following evidence:

- [`sample_manifest.json`](week2b/sample_manifest.json): sample selection, original labels, sources, exclusions, and checksums.
- [`metrics.json`](week2b/outputs/metrics.json): object counts/rates, timing records, settings, versions, and model provenance.
- [`predictions.json`](week2b/outputs/predictions.json): image-level candidates, all detected objects, and matched/unmatched boxes.
- [`annotated/`](week2b/outputs/annotated/): detection images suitable for a demo.
- [`contact_sheet.jpg`](week2b/outputs/contact_sheet.jpg): the inspected overview of this recorded sample run, with orange ground-truth and green prediction boxes. It is a saved inspection artifact; the evaluation command regenerates the individual annotated images.

To use your own photos, put them in `week2b\custom_images` and run:

```powershell
.\.venv\Scripts\python.exe week2b\evaluate.py --source week2b\custom_images --output week2b\outputs_custom --include-all
```

Without annotations, this mode produces candidates and timing but leaves accuracy metrics unavailable. It was verified using a single sample image as an unlabeled source. Use the separate output directory to preserve the annotated experiment's results.

### Setup in a fresh checkout

The tested environment is Windows with Python 3.12.4. The lock file captures the exact installed versions, including CPU PyTorch. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r week2b\requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe week2b\evaluate.py --prepare --include-all
```

[`requirements.txt`](week2b/requirements.txt) is the shorter dependency specification; [`requirements-lock.txt`](week2b/requirements-lock.txt) records this run's environment. Use the lock file for the same setup. Large model/data downloads and the virtual environment are ignored by Git and recreated by the commands above.

### Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s week2b -p test_week2b.py -v
.\.venv\Scripts\python.exe -m pip check
```

All four tests passed: IoU/degenerate boxes, duplicate and wrong-class matching, unknown-distance/direction/attention output, and undefined metric denominators. The dependency check found no broken requirements. The annotated sample experiment and the unlabeled-input mode both completed successfully.

### Suggested two-minute demo

1. Explain the three proposed categories and why they fit the semester scope.
2. Run the sample preparation and evaluation commands; show one successful annotated detection and one miss/false positive.
3. Open the structured predictions and point out the image direction and unknown distance.
4. Show TP/FP/FN and median/p95 CPU latency. State the COCO128 overlap limitation before interpreting the numbers.
5. Name Open Images, COCO, and NYU Depth V2; explain that independent project-camera testing and depth integration are the next steps.

**Ready-to-say update:** “We picked chair obstacles, large furniture, and portable bags as a manageable initial scope. We ran a pretrained YOLO11n detector and built a reproducible evaluation workflow with annotated outputs, false positives/negatives, and CPU timing. We have two immediate fine-tuning dataset candidates and a third source for depth evaluation. The output currently gives object candidates and image direction; reliable distance and path relevance need the navigation team's depth and geometry.”

## 8. Immediate follow-up and final checklist

For the next meaningful evaluation, collect a small independent phone-camera set: furniture in and beside a walking route, bags on the floor and carried/on tables, clear-path controls, dim light, occlusion, and partial views. Label object boxes and path relevance separately. Keep rooms/households or capture sessions separate across train/validation/test splits; adjacent frames from the same recording should stay in one split. Tune thresholds on validation data, then report untouched test results. These are follow-up recommendations, not unfinished Week 2b training tasks.

- [x] Small semester scope proposed: chairs, large furniture, and portable bags.
- [x] Existing detector selected and actually tested on sample images.
- [x] Three dataset candidates researched, with relevant labels, access, limitations, and terms.
- [x] Runnable prototype and results saved in the local `hazard-detection/main` feature branch.
- [x] Plain-English inputs/outputs, coordinate assumptions, and neighboring-team handoffs documented.
- [x] Verified demo command, annotated examples, measured results, and meeting talk track prepared.
- [ ] Team handoff: publish the local branch to the [shared project repository](https://github.com/ben451P/lowvision-navigation-SIGAIDA) if the meeting requires a remote branch. No GitHub push or shared-document edit has been performed.

**Suggested division for the meeting:** Caden can walk through the prototype and metrics; Akshay can discuss the hazard scope and dataset choices. This is a suggested division, not a record of who performed each task.
