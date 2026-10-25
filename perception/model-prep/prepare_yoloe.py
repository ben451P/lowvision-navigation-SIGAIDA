import os
from pathlib import Path

import ultralytics
from ultralytics import YOLOE

# 1. Load the pretrained model
models_dir = Path(__file__).resolve().parent.parent / "models"

model_path = models_dir / Path("yoloe-26n-seg.pt")

model = YOLOE(str(model_path))

# 2. Choose the object classes
classes = [
    "person",
    "chair",
    "table",
    "door",
    "towel",
    "backpack",
]

# 3. Configure the model's vocabulary
original_dir = Path.cwd()

try:
    os.chdir(models_dir)
    model.set_classes(classes)
finally:
    os.chdir(original_dir)

# 4. Display the configuration
print("Ultralytics version:", ultralytics.__version__)
print("Checkpoint: yoloe-26n-seg.pt")
print("Class mapping:", model.names)  # Allows us to inspect the class ID-to-name mapping

# 5. Save class embeddings for later export
model.save_prompt_embeddings(str(models_dir / "sigaida_vocab.npz"))
