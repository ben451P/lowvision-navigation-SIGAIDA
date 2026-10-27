from pathlib import Path
import ultralytics
from ultralytics import YOLOE

models_dir = Path(__file__).resolve().parent.parent / "models"

checkpoint = models_dir / Path("yoloe-26n-seg.pt")
vocab_file = models_dir / Path("sigaida_vocab.npz")

# 1. Check that the local preparation files exist
assert checkpoint.is_file(), f"Missing checkpoint: {checkpoint}"
assert vocab_file.is_file(), f"Missing vocabulary: {vocab_file}"

# 2. Load the pretrained PyTorch model
model = YOLOE(str(checkpoint))

# 3. Apply saved vocab embeddings
model.load_prompt_embeddings(str(vocab_file))

# 4. Verify that the embeddings use the correct class mapping.
classes = [
    "person",
    "chair",
    "table",
    "door",
    "towel",
    "backpack",
]

assert len(model.names) == len(classes), "Unexpected class count"
actual_classes = [model.names[i] for i in range(len(classes))]

print("Ultralytics version:", ultralytics.__version__)
print("Model task:", model.task)
print("Loaded class mapping:", actual_classes)

assert model.task == "segment", "Unexpected model task"
assert actual_classes == classes, "Vocab mismatch!"

# 5. Export the configured model to ONNX.
export_settings = {
    "format": "onnx",
    "imgsz": 640,
    "batch": 1,
    "dynamic": False,
    "nms": False,
    "simplify": False,
    "device": "cpu",
}

print("Export settings:", export_settings)

exported_path = model.export(**export_settings)

# 6. Check if an ONNX file was actually created.
output = Path(exported_path)
expected_output = models_dir / "yoloe-26n-seg.onnx"

assert output.is_file(), "Exported ONNX file not found!"
assert output.resolve() == expected_output.resolve(), (
    f"ONNX exported to unexpected location: {output}"
)

print("Export successful:", output.resolve())
print("Exported file size (MB):", round(output.stat().st_size / 1_000_000, 2))
