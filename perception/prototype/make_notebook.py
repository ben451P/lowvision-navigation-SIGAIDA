"""Regenerate the self-contained Colab notebook from the actual pipeline source."""

import json
from pathlib import Path


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text, hidden=False):
    return {"cell_type": "code", "execution_count": None, "outputs": [],
            "metadata": {"cellView": "form"} if hidden else {},
            "source": text.splitlines(True)}


folder = Path(__file__).resolve().parent
source = (folder / "pipeline.py").read_text()
module = source.split('\nif __name__ == "__main__":')[0]
cells = [
    markdown("# Week 4: find objects in a photo\n\n"
             "**Upload a photo → enter object names → see labeled boxes.**\n\n"
             "Click the ▶ button on each code box, in order. No training is needed. "
             "The first run downloads model files and may take a few minutes. "
             "Photos are uploaded to your Colab session for processing.\n"),
    markdown("## 1. Install the model software\nRun once when starting a fresh Colab session.\n"),
    code('%pip install -q "ultralytics==8.4.183" "opencv-python==4.14.0.94"\n'),
    markdown("## 2. Load the pipeline\nRun this box once. It contains the same program as `pipeline.py`; "
             "you do not need to edit it.\n"),
    code('# @title Load the object-finder program\n' + module, hidden=True),
    markdown("## 3. Upload one photo\nClick **Choose Files** after running this box. Use a JPG or PNG.\n"),
    code('from google.colab import files\n\nuploaded = files.upload()\n'
         'if len(uploaded) != 1:\n'
         '    raise ValueError("Please run this box again and select exactly one photo.")\n'
         'photo = next(iter(uploaded))\nprint("Selected:", photo)\n'),
    markdown("## 4. Choose objects and run\nEdit the words below. Start with `chair,towel,hat` and "
             "confidence `0.25`. A lower threshold allows more guesses, including wrong ones. "
             "Change one setting at a time when comparing results.\n"),
    code('# @title Find objects\n'
         'descriptions = "chair,towel,hat" # @param {type:"string"}\n'
         'confidence = 0.25 # @param {type:"number"}\n\n'
         'experiment = run_pipeline(\n'
         '    image_path=photo,\n'
         '    descriptions=descriptions,\n'
         '    confidence=confidence,\n'
         '    output_root="results",\n'
         '    model=globals().get("cached_model"),\n'
         ')\n'
         'cached_model = experiment["model"]\n\n'
         'from IPython.display import display, Image\n'
         'display(Image(filename=experiment["image"]))\n'),
    markdown("## 5. Download this experiment\nThe ZIP contains the labeled photo, exact settings "
             "and detections, plus a review template. Fill in which predictions were right, "
             "wrong, or missing.\n"),
    code('import shutil\n\n'
         'archive = shutil.make_archive(experiment["directory"], "zip", experiment["directory"])\n'
         'files.download(archive)\n'),
    markdown("## Try another experiment\nUpload another photo in step 3, or change the words/threshold "
             "in step 4 and run it again. Earlier results stay in separate folders. "
             "Download results before ending the Colab session.\n\n"
             "This is the Python prototype. Its timing does not measure phone speed. "
             "The repository also includes a native C++ runner. See perception/README.md "
             "for export, build and run instructions. This notebook uses Python.\n\n"
             "[Official model instructions](https://docs.ultralytics.com/models/yoloe/)\n"),
]
notebook = {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"},
                         "colab": {"name": "Week4_Object_Finder.ipynb"}}, "cells": cells}
for index, cell in enumerate(cells):
    cell["id"] = f"wk4-cell-{index}"
path = folder / "Week4_Object_Finder.ipynb"
path.write_text(json.dumps(notebook, indent=2) + "\n")
print(path)
