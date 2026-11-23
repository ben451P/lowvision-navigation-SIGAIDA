"""Generate the shared SIGAIDA vocabulary without exporting the model."""

import os
from pathlib import Path

from model_config import (
    CHECKPOINT_NAME, CLASSES, TEXT_PROMPTS, VOCAB_NAME, check_ultralytics_version,
    models_parser, require_file, validate_classes,
)


def main(argv=None):
    args = models_parser(__doc__).parse_args(argv)
    models_dir = args.models_dir.resolve()
    checkpoint = require_file(models_dir / CHECKPOINT_NAME, "checkpoint")
    check_ultralytics_version()
    from ultralytics import YOLOE

    model = YOLOE(str(checkpoint))
    if model.task != "segment":
        raise ValueError(f"Expected segmentation checkpoint, found {model.task}")
    original_dir = Path.cwd()
    try:
        # The text encoder may download/cache assets relative to the working directory.
        os.chdir(models_dir)
        embeddings = model.get_text_pe(list(TEXT_PROMPTS))
        model.set_classes(list(CLASSES), embeddings)
    finally:
        os.chdir(original_dir)
    validate_classes(model.names)
    model.save_prompt_embeddings(str(models_dir / VOCAB_NAME))
    print("Saved vocabulary:", models_dir / VOCAB_NAME)
    print("Class mapping:", model.names)


if __name__ == "__main__":
    main()
