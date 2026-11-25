"""Extract a small, reproducible demo pack from the downloaded PODS dataset.

Run: python -m ml.prepare_demo_data
The images are real dataset photos cropped using annotations, not generated scenes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import shutil

from ml.images import box_crop
from ml.pods import PODS, decode, decode_mask, load_split


ITEMS = {
    "mug": ("mugs_black_neurips", "mug"),
    "bottle": ("bottles_adobe", "bottle"),
    "shoe": ("shoes_black_asic", "shoe"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("ml/data/demo/public_items"))
    args = parser.parse_args()
    output = args.out.resolve()
    info = json.loads((Path(PODS) / "pods_info.json").read_text())
    train, test = load_split("train"), load_split("test_dense")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "https://huggingface.co/datasets/chaenayo/PODS",
        "license": "MIT, as declared in the source dataset card",
        "description": "Separate same-category crops simulate the perception hand-off; they are not one camera frame.",
        "selection": "Fixed identities and first rows of each split, chosen without checking model scores.",
        "items": {},
    }

    def save_row(frame, row_index, stem, split):
        record = frame.iloc[int(row_index)]
        image, mask = decode(record["image"]), decode_mask(record["mask"])
        box = mask.getbbox()
        crop = box_crop(image, box, pad=0.1)
        crop_mask = box_crop(mask, box, pad=0.1)
        image_path = output / f"{stem}.jpg"
        mask_path = output / f"{stem}.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path = image_path.parent / "photos" / image_path.name
        mask_path = mask_path.parent / "masks" / mask_path.name
        image_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(image_path, quality=95)
        crop_mask.save(mask_path)
        return {
            "photo": str(image_path.relative_to(output)),
            "mask": str(mask_path.relative_to(output)),
            "source_split": split, "source_row": int(row_index),
            "source_item": str(record["label"]),
            "scene_type": str(record["scene_type"]),
        }

    for label, (target, category) in ITEMS.items():
        others = sorted(name for name, cat in info["class_to_sc"].items()
                        if cat == category and name != target)
        enrolled = [save_row(train, i, f"{label}/enroll/view_{j:02d}", "train")
                    for j, i in enumerate(train.index[train["label"] == target], 1)]
        scenarios = {}
        for case, scene, present in [
            ("present_easy", "in_distribution", True),
            ("present_hard", "pose_and_distractors", True),
            ("absent", "distractors", False),
        ]:
            names = others[:2] + [target] + others[2:4] if present else others[:5]
            candidates = []
            for j, name in enumerate(names, 1):
                indices = test.index[(test["label"] == name) & (test["scene_type"] == scene)]
                candidates.append(save_row(test, indices[0], f"{label}/{case}/candidate_{j:02d}", "test_dense"))
            scenarios[case] = {"expected_index": 2 if present else None, "candidates": candidates}
        manifest["items"][label] = {"category": category, "source_item": target,
                                    "enrollment": enrolled, "scenarios": scenarios}

    (output / "answers.json").write_text(json.dumps(manifest, indent=2) + "\n")
    card = Path(PODS) / "README.md"
    if card.exists():
        shutil.copy2(card, output / "SOURCE_README.md")

    root = Path(__file__).resolve().parent.parent
    script = '''#!/usr/bin/env bash
set -euo pipefail
cd REPO_ROOT
data_root=DATA_ROOT
items=(mug bottle shoe)
if [[ $# -gt 0 ]]; then items=("$@"); fi
for item in "${items[@]}"; do
  case "$item" in mug|bottle|shoe) ;; *) echo "Choose mug, bottle, or shoe" >&2; exit 2 ;; esac
  echo "Enrolling $item"
  .venv/bin/python -m ml.demo --db "$data_root/items.db" enroll "$item" \\
    --photos "$data_root/$item/enroll/photos/"*.jpg \\
    --masks "$data_root/$item/enroll/masks/"*.png --category "$item" --threshold 0.6
  for scenario in present_easy present_hard absent; do
    echo "$item / $scenario (see answers.json for the expected answer)"
    .venv/bin/python -m ml.demo --db "$data_root/items.db" identify "$item" \\
      --candidates "$data_root/$item/$scenario/photos/"*.jpg \\
      --masks "$data_root/$item/$scenario/masks/"*.png
  done
done
'''.replace("REPO_ROOT", shlex.quote(str(root))).replace("DATA_ROOT", shlex.quote(str(output)))
    runner = output / "run_demo.sh"
    runner.write_text(script)
    runner.chmod(0o755)
    (output / "README.md").write_text('''# Ready-to-run personal item demo

Real public photos from PODS, with source annotations used to prepare crops and masks.
Three target items: a black NeurIPS mug, an Adobe bottle, and a black Asics shoe.
Each item has 3 enrollment photos and three tests containing 5 same-category candidates.

From the project root:

```bash
bash ml/data/demo/public_items/run_demo.sh mug
```

Replace `mug` with `bottle` or `shoe`, or omit the argument to run all three.
The current project encoder is used. Weights must be cached or downloaded on first use.
The demo does not require a detector, camera, or cloud service.

Expected answers (zero-based indices):
- `present_easy`: index 2, file `candidate_03.jpg`.
- `present_hard`: index 2, file `candidate_03.jpg`.
- `absent`: null; none of the candidates is the enrolled object.

These are ground-truth answers, not promises about model behavior. The 0.6 threshold is
the existing uncalibrated demo setting; false accepts and misses are worth showing.
No photos were selected based on how the model scored them. Test photos are distinct
from enrollment photos, but candidates are drawn from separate photos, not one scene.

Each scenario has `photos/` and corresponding `masks/`. `answers.json` records each
image's original item, split, and row. `SOURCE_README.md` is the source dataset card.
Source: https://huggingface.co/datasets/chaenayo/PODS (dataset card declares MIT).
''')
    count = len(list(output.rglob("*.jpg")))
    print(f"Prepared {count} photos and matching masks in {output}")
    print(f"Run: bash {runner} mug")


if __name__ == "__main__":
    main()
