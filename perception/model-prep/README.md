# YOLOE-26n Model Preparation

This directory contains Python scripts for preparing, exporting, and inspecting the YOLOE-26n segmentation model used by SIGAIDA's C++ perception pipeline.

## 1. Directory Structure

```text
perception/
├── model-prep/
│   ├── prepare_yoloe.py
│   ├── export_yoloe.py
│   ├── inspect_onnx.py
│   └── README.md
│
└── models/
    ├── yoloe-26n-seg.pt
    ├── yoloe-26n-seg.onnx
    ├── sigaida_vocab.npz
    └── mobileclip2_b.ts
```

## 2. Target Classes

The model is configured to recognize the following six classes:

| Class ID | Class Name |
| -------- | ---------- |
| 0        | person     |
| 1        | chair      |
| 2        | table      |
| 3        | door       |
| 4        | towel      |
| 5        | backpack   |

The class vocabulary is listed explicitly in `prepare_yoloe.py` and checked again in `export_yoloe.py`.

**Important:** Class IDs depend on this exact ordering.

## 3. Python Environment Setup

Run the following commands in Windows PowerShell from `perception/model-prep/`.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install ultralytics==8.4.189 onnx
```

The model was prepared and exported using Ultralytics version `8.4.189`.

## 4. Model Preparation

Place the pretrained checkpoint `yoloe-26n-seg.pt` in `perception/models/`.

Run:

```powershell
python .\prepare_yoloe.py
```

This script:

1. Loads the pretrained PyTorch checkpoint.
2. Configures the target classes using `model.set_classes()`.
3. Generates class embeddings using the MobileCLIP text encoder.
4. Saves the vocabulary embeddings and class mapping to `sigaida_vocab.npz`.

The text encoder `mobileclip2_b.ts` may be downloaded automatically if it is unavailable.

If `sigaida_vocab.npz` already exists with the correct vocabulary, preparation does not need to be repeated before export.

## 5. Export to ONNX

Run:

```powershell
python .\export_yoloe.py
```

The script loads the pretrained checkpoint, restores the saved vocabulary embeddings, verifies the class mapping, and exports the configured model.

### Export Settings

| Setting             | Value              |
| ------------------- | ------------------ |
| Source checkpoint   | `yoloe-26n-seg.pt` |
| Export format       | ONNX               |
| Image size          | 640 × 640          |
| Batch size          | 1                  |
| Precision           | FP32               |
| Dynamic dimensions  | False              |
| NMS                 | False              |
| Simplify            | False              |
| Device              | CPU                |
| Ultralytics version | 8.4.189            |

The exported model is saved as `perception/models/yoloe-26n-seg.onnx`.

`nms=False` selects the YOLO26 end-to-end NMS-free prediction path.

## 6. Inspect the ONNX Model

Run:

```powershell
python .\inspect_onnx.py
```

This script validates the ONNX graph and prints its inputs, outputs, data types, opset, and metadata.

### Verified ONNX Model Specifications

| Property            | Value               |
| ------------------- | ------------------- |
| ONNX IR version     | 8                   |
| ONNX opset          | 18                  |
| Input name          | `images`            |
| Input shape         | `[1, 3, 640, 640]`  |
| Input dtype         | FLOAT (FP32)        |
| First output        | `output0`           |
| First output shape  | `[1, 300, 38]`      |
| Second output       | `output1`           |
| Second output shape | `[1, 32, 160, 160]` |
| Output dtypes       | FLOAT (FP32)        |
| Model task          | Segmentation        |
| End-to-end          | True                |

The first output is expected to contain detection predictions, including bounding boxes, scores, class IDs, and segmentation mask coefficients.

The second output contains segmentation mask prototypes.

These shapes have been confirmed through ONNX inspection. Prediction semantics and detection correctness still require runtime inference testing.

## 7. C++ Integration Notes

The exported ONNX model is intended for inference using ONNX Runtime in C++.

The C++ inference pipeline will need to:

1. Load `yoloe-26n-seg.onnx`.
2. Preprocess camera images into tensors matching the input specification.
3. Run ONNX Runtime inference.
4. Interpret the output tensors.
5. Convert predictions into structured SIGAIDA detections.

Ordinary inference does not require the original PyTorch checkpoint, MobileCLIP text encoder, or saved vocabulary `.npz` file because the export contains the configured model.

The C++ implementation must preserve the six-class mapping documented above.

**Current validation status:** PyTorch preparation, ONNX export, and ONNX structural inspection have succeeded. Python ONNX Runtime inference and C++ integration are separate follow-up tasks.

## 8. Artifact Management

Model files such as `.pt`, `.onnx`, and TorchScript `.ts` files may be too large for ordinary Git tracking.

Preparation scripts should be committed to Git. Binary model artifacts should be shared through an agreed storage location or tracked through Git LFS if adopted by the team.

Before using the model, confirm that the exported ONNX file and its class mapping correspond to the documented version.

## 9. Parts 3 and 4

See [Python references and C++ integration](INFERENCE.md). The implementation supports
this NMS-free export; final validation still requires the separately shared ONNX file.
