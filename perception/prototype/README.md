# Week 4: find objects you describe

**Photo + words -> YOLOE -> labeled photo + saved results.**

This Python prototype lets you test the description-driven part alongside
the C++ detector. It uses pretrained YOLOE-26n with text prompts. Changing the words
changes what it searches for; it does not train the model or learn from mistakes.

## Easiest way: Google Colab

1. Open https://colab.research.google.com/ and choose **File -> Upload notebook**.
2. Upload `Week4_Object_Finder.ipynb` from this folder.
3. Run the code boxes from top to bottom with the play buttons.
4. Choose your photo when asked, then edit the object names and run the detector.
5. Look at the result and download the experiment ZIP with the last code box.

Use a JPG or PNG. The first run needs internet to download the model and its text
encoder. Keep this notebook for the meeting; each experiment produces a labeled
photo, detection details, and a short review template. CPU works for this basic test.
The notebook contains a copy of `pipeline.py`, so it works without uploading source files.

## Run on your computer

Use Python 3.10 or newer. From the repository root on macOS/Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r perception/prototype/requirements.txt
python perception/prototype/pipeline.py /path/to/photo.jpg --prompts "chair,towel,hat"
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell.

For another experiment, use the same photo and change one setting:

```sh
python perception/prototype/pipeline.py /path/to/photo.jpg --prompts "chair,towel,hat" --confidence 0.10
```

Lower confidence allows more guesses, including more wrong ones. A model score
is not a calibrated probability. A successful run can have zero detections.

## What gets saved

Every run gets its own folder under `results/`:

- `annotated.jpg`: the photo with boxes and labels.
- `detections.json`: labels, scores, box coordinates, model/version, prompts,
  threshold, image hash and processing times.
- `review.md`: a short experiment record to fill in for your team document.

JSON boxes are `[left, top, right, bottom]` in original-image pixels. They describe
image locations, not distance in meters. Manual review is needed to judge accuracy.

## A small test plan

Try a clear chair photo, a towel photo, a photo containing a hat, and a photo with
none of the requested objects. Then try dim lighting, blur and partly hidden objects.
Keep the model, object list and threshold fixed when comparing lighting conditions.
To investigate the hat/towel mistake, change only the threshold first, then only the
prompt list. Do not change both together if you want to know which change helped.

## C++ integration

The [native pipeline](../docs/RAW_PIPELINE.md#run-the-description-driven-c-pipeline) now uses
Python to prepare the requested categories, then runs image detection in C++ with
ONNX Runtime. It saves the same kinds of outputs as this notebook. The helper
exports once per object list and reuses the model for later photos.

Changing categories requires another export; this does not train the model or
correct its mistakes. See [validation and limitations](VALIDATION.md).

## Sources and maintenance

- [Official YOLOE usage, installation and export limitations](https://docs.ultralytics.com/models/yoloe/)
- [Ultralytics licensing](https://www.ultralytics.com/license)

After editing `pipeline.py`, run `python perception/prototype/make_notebook.py` to
refresh the self-contained notebook. The package version is pinned for reproducibility.
