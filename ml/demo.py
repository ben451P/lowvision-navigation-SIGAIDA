"""Enroll and identify personal items using already-cropped photos.

Run `python -m ml.demo --help` from the repository root.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.images import open_image
from ml.personal_identifier import PersonalIdentifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="ml/data/demo/items.db")
    parser.add_argument("--embedder", default="dinov2-small+siglip-base@0.85")
    parser.add_argument("--device", default=None)
    commands = parser.add_subparsers(dest="command", required=True)

    enroll = commands.add_parser("enroll", help="Save an item from several cropped photos")
    enroll.add_argument("label")
    enroll.add_argument("--photos", nargs="+", required=True)
    enroll.add_argument("--masks", nargs="+", help="One mask per photo, in the same order")
    enroll.add_argument("--category", default=None)
    enroll.add_argument("--size-cm", type=float, default=None)
    enroll.add_argument("--threshold", type=float, default=0.6,
                        help="Starting similarity threshold; calibrate on your own negative crops")

    identify = commands.add_parser("identify", help="Choose a candidate crop, or return none")
    identify.add_argument("label")
    identify.add_argument("--candidates", nargs="+", required=True)
    identify.add_argument("--masks", nargs="+", help="One mask per candidate, in the same order")
    args = parser.parse_args()

    paths = args.photos if args.command == "enroll" else args.candidates
    if args.masks and len(args.masks) != len(paths):
        parser.error("Supply exactly one mask for each photo or candidate.")
    for path in paths + (args.masks or []):
        if not Path(path).is_file():
            parser.error(f"Image does not exist: {path}")
    if args.command == "identify" and not Path(args.db).is_file():
        parser.error("No saved items yet. Run the enroll command first.")

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    identifier = PersonalIdentifier(args.db, embedder=args.embedder, device=args.device)
    crops = [open_image(path) for path in paths]
    masks = [open_image(path).convert("L") for path in args.masks] if args.masks else None
    if args.command == "enroll":
        item_id = identifier.enroll(args.label, crops, masks=masks, category=args.category,
                                    threshold=args.threshold, real_size_cm=args.size_cm)
        print(json.dumps({"saved": args.label, "item_id": item_id, "photos": len(crops), "database": args.db}))
    else:
        result = identifier.identify(args.label, crops, masks=masks)
        result["file"] = paths[result["index"]] if result["index"] is not None else None
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
