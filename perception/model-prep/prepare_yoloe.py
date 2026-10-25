import ultralytics
from ultralytics import YOLOE

# 1. Load the pretrained model
model = YOLOE("yoloe-26n-seg.pt")

# 2. Choose the object classes
classes = [
    "person",
    "chair",
    "table",
    "door",
    "towel",
    "backpack"
]

# 3. Configurate the model's vocab
model.set_classes(classes)

# 4. Display the configuration
print("Ultralytics version: ", ultralytics.__version__)
print("Checkpoint: yoloe-26n-seg.pt")
print("Class mapping: ", model.names) # Allow us to inspect the class ID-to-name mapping

# 5. Save class embeddings for the later export
model.save_prompt_embeddings("sigaida_vocab.npz")