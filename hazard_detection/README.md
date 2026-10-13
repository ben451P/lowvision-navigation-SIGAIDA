# Hazard Detection / Model Evaluation — Week 3

YOLO11n inference and fine-tuning for **backpacks, suitcases, chairs, couches, and dining tables**. Run these commands from the repository root.

## Setup

Python 3.12 was tested. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r hazard_detection\requirements.txt
```

If the existing project environment is installed, use it directly. Pretrained `yolo11n.pt` downloads automatically when missing; last week's cached checkpoint is reused when available.

## Run YOLO11

```powershell
.\.venv\Scripts\python.exe hazard_detection\run_yolo11.py --source path\to\image.jpg
```

`--source` also accepts a folder, video file, or webcam index. For a live demo:

```powershell
.\.venv\Scripts\python.exe hazard_detection\run_yolo11.py --source 0 --show --max-frames 300
```

Outputs go to `hazard_detection/runs/predict/`: annotated images/videos and `predictions.json` with class names, confidence, boxes and frame metadata. Existing output directories increment automatically. Press **q** to stop the preview.

## Prepare COCO 2017 and fine-tune

COCO has exact labels for all five objects. The helper downloads the official annotation archive (~241 MB), then at most 500 training and 100 validation images by default, without downloading the complete image archives.

```powershell
.\.venv\Scripts\python.exe hazard_detection\prepare_coco.py
.\.venv\Scripts\python.exe hazard_detection\train_yolo11.py --epochs 30 --batch 8
```

Sampling is seeded. Native `train2017` and `val2017` remain separate. Each selected image retains every target-class instance; images containing target crowd annotations are excluded. A manifest records sources, licenses, class mapping and image checksums. Explicit image lists keep old cached images out of later selections.

Training defaults to CPU with four threads and zero loader workers. Add `--device 0` with a CUDA-enabled PyTorch installation to use a GPU. Use `--check-data` to validate labels and splits before training.

Training saves `weights/best.pt`, `weights/last.pt`, `results.csv`, and `training_summary.json` under `hazard_detection/runs/train/`. It prints the actual checkpoint path. Run the trained model with:

```powershell
.\.venv\Scripts\python.exe hazard_detection\run_yolo11.py --source path\to\image.jpg --model hazard_detection\runs\train\yolo11n_coco_hazards\weights\best.pt
```

## Quick verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s hazard_detection -p "test_*.py" -v
.\.venv\Scripts\python.exe hazard_detection\prepare_coco.py --train-per-class 2 --val-per-class 1
.\.venv\Scripts\python.exe hazard_detection\train_yolo11.py --epochs 1 --batch 2 --imgsz 320 --name smoke_test
```

Verified: 14 unit checks, image/video inference, one CPU training epoch on 10 training and 5 validation images, and inference using the resulting five-class checkpoint. The epoch verifies the pipeline; it does not establish improved accuracy. COCO overlaps YOLO11's pretraining data, so new household images are still needed for independent evaluation. Object boxes alone do not measure distance or path obstruction.

Data, downloaded weights and generated runs stay local and are ignored by Git.

Sources: [YOLO11](https://docs.ultralytics.com/models/yolo11/), [training API](https://docs.ultralytics.com/modes/train/), [COCO downloads](https://cocodataset.org/#download), [COCO terms](https://cocodataset.org/#termsofuse).
