#!/usr/bin/env python
"""Object-centric baseline on DreamBooth: leave one photo out and match it
against the other photos of each object. This is a closed-set identity test.
Run: python -m ml.eval_instance_retrieval --backbones dinov2-small --modes full
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
from ml.embeddings import BACKBONES, Embedder, pick_device
from ml.images import open_image, center_crop
from ml.metrics import auc

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(HERE, "data", "dreambooth", "dataset")
DEFAULT_CLASSES = os.path.join(HERE, "data", "dreambooth", "dataset", "prompts_and_classes.txt")


# ----------------------------------------------------------------------------- data
def load_classes(path: str) -> dict[str, str]:
    mapping = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if "," in line and not line.startswith("subject_name"):
                a, b = line.split(",", 1)
                mapping[a.strip()] = b.strip()
            if line.startswith("Prompts"):
                break
    return mapping


def load_dataset(root: str, classes: dict[str, str]):
    items = []  # (path, subject, class)
    for subj in sorted(os.listdir(root)):
        d = os.path.join(root, subj)
        if not os.path.isdir(d):
            continue
        paths = sorted(p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png")))
        for p in paths:
            items.append((p, subj, classes.get(subj, subj)))
    return items


def evaluate(E: np.ndarray, subjects: list[str], classes: list[str]) -> dict:
    N = len(subjects)
    subj_arr = np.array(subjects)
    uniq = sorted(set(subjects))
    S = E @ E.T  # cosine, since L2-normalised

    # --- leave-one-out nearest prototype
    proto_correct = 0
    proto_class_correct = 0
    nn_correct = 0
    nn_class_correct = 0
    confusions = defaultdict(int)
    for i in range(N):
        best, best_s = -2.0, None
        for s in uniq:
            idx = np.where((subj_arr == s) & (np.arange(N) != i))[0]
            if len(idx) == 0:
                continue
            p = E[idx].mean(0)
            p = p / (np.linalg.norm(p) + 1e-9)
            sim = float(E[i] @ p)
            if sim > best:
                best, best_s = sim, s
        proto_correct += best_s == subjects[i]
        pred_cls = classes[subjects.index(best_s)]
        proto_class_correct += pred_cls == classes[i]
        if best_s != subjects[i]:
            confusions[f"{subjects[i]} -> {best_s}"] += 1
        # 1-NN
        sims = S[i].copy(); sims[i] = -2
        j = int(sims.argmax())
        nn_correct += subjects[j] == subjects[i]
        nn_class_correct += classes[j] == classes[i]

    # --- pairwise groups
    same_inst, same_cls_diff_inst, diff_cls = [], [], []
    for i, j in itertools.combinations(range(N), 2):
        v = float(S[i, j])
        if subjects[i] == subjects[j]:
            same_inst.append(v)
        elif classes[i] == classes[j]:
            same_cls_diff_inst.append(v)
        else:
            diff_cls.append(v)
    same_inst, same_cls_diff_inst, diff_cls = map(np.array, (same_inst, same_cls_diff_inst, diff_cls))

    # --- accuracy restricted to classes that have >1 instance (the personal-object case)
    multi = {c for c in set(classes) if len({s for s, cc in zip(subjects, classes) if cc == c}) > 1}
    hard_idx = [i for i in range(N) if classes[i] in multi]
    hard_correct = 0
    for i in hard_idx:
        cand = [s for s in uniq if classes[subjects.index(s)] == classes[i]]
        best, best_s = -2.0, None
        for s in cand:
            idx = np.where((subj_arr == s) & (np.arange(N) != i))[0]
            if len(idx) == 0:
                continue
            p = E[idx].mean(0); p /= (np.linalg.norm(p) + 1e-9)
            sim = float(E[i] @ p)
            if sim > best:
                best, best_s = sim, s
        hard_correct += best_s == subjects[i]

    return {
        "n_images": N,
        "n_subjects": len(uniq),
        "proto_top1": proto_correct / N,
        "proto_top1_class": proto_class_correct / N,
        "nn_top1": nn_correct / N,
        "nn_top1_class": nn_class_correct / N,
        "within_class_top1": hard_correct / max(1, len(hard_idx)),
        "within_class_n": len(hard_idx),
        "sim_same_instance": float(same_inst.mean()),
        "sim_same_class_other_instance": float(same_cls_diff_inst.mean()),
        "sim_other_class": float(diff_cls.mean()),
        "gap_instance_vs_sameclass": float(same_inst.mean() - same_cls_diff_inst.mean()),
        "auc_instance_vs_sameclass": auc(same_inst, same_cls_diff_inst),
        "auc_instance_vs_any": auc(same_inst, np.concatenate([same_cls_diff_inst, diff_cls])),
        "top_confusions": sorted(confusions.items(), key=lambda kv: -kv[1])[:8],
    }


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--classes", default=DEFAULT_CLASSES)
    ap.add_argument("--backbones", nargs="+", default=["dinov2-small", "dinov2-base", "siglip-base"])
    ap.add_argument("--poolings", nargs="+", default=["cls"], help="dino only: cls|mean|cls+mean|gem")
    ap.add_argument("--modes", nargs="+", default=["full"], choices=["full", "center"], help="whole photo or center crop")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs", "results.json"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    classes_map = load_classes(args.classes)
    items = load_dataset(args.root, classes_map)
    paths = [p for p, _, _ in items]
    subjects = [s for _, s, _ in items]
    classes = [c for _, _, c in items]
    print(f"{len(items)} images, {len(set(subjects))} subjects, {len(set(classes))} classes, device={device}")

    raw = [open_image(p) for p in paths]

    results = []
    for mode in args.modes:
        if mode == "full":
            images = raw
        elif mode == "center":
            images = [center_crop(im) for im in raw]
        else:
            raise ValueError(mode)

        for name in args.backbones:
            poolings = args.poolings if BACKBONES.get(name, (None, "ensemble"))[1] == "dino" else ["cls" if "+" in name else "proj"]
            for pooling in poolings:
                t0 = time.time()
                try:
                    emb = Embedder(name, device, pooling)
                except Exception as e:  # gated / missing model
                    print(f"skip {name}: {type(e).__name__}: {str(e)[:120]}")
                    continue
                E = emb.embed(images)
                dt = time.time() - t0
                m = evaluate(E, subjects, classes)
                m.update({"backbone": name, "pooling": pooling, "mode": mode, "seconds": round(dt, 1)})
                results.append(m)
                print(
                    f"[{mode:7s}] {name:14s} {pooling:8s} "
                    f"proto@1={m['proto_top1']:.3f} nn@1={m['nn_top1']:.3f} "
                    f"within-class@1={m['within_class_top1']:.3f} "
                    f"sim(same/sameclass/other)={m['sim_same_instance']:.3f}/{m['sim_same_class_other_instance']:.3f}/{m['sim_other_class']:.3f} "
                    f"AUC(inst vs sameclass)={m['auc_instance_vs_sameclass']:.3f}  ({dt:.0f}s)",
                    flush=True,
                )
                del emb
                if device == "mps":
                    torch.mps.empty_cache()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")

    # markdown summary
    print("\n| mode | backbone | pool | proto@1 | 1-NN@1 | within-class@1 | same-inst | same-class-other | other-class | AUC inst/sameclass |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m in results:
        print(
            f"| {m['mode']} | {m['backbone']} | {m['pooling']} | {m['proto_top1']:.3f} | {m['nn_top1']:.3f} | "
            f"{m['within_class_top1']:.3f} | {m['sim_same_instance']:.3f} | {m['sim_same_class_other_instance']:.3f} | "
            f"{m['sim_other_class']:.3f} | {m['auc_instance_vs_sameclass']:.3f} |"
        )


if __name__ == "__main__":
    main()
