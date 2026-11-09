#!/usr/bin/env python
"""Compare image encoders, box versus mask preparation, and matching rules
on PODS. Enrollment uses three photos per object; evaluation uses 1,200 images.
Run: python -m ml.eval_mask_vs_box --backbones siglip-base
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from ml.embeddings import Embedder, pick_device
from ml.pods import PODS, decode, load_split, decode_mask as mask_of, paired_crops as crops

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["dinov2-small", "mobileclip-s0", "siglip-base", "dinov2-small+mobileclip-s0", "dinov2-small+siglip-base"])
    ap.add_argument("--out", default=os.path.join(HERE, "outputs", "mask_vs_box.json"))
    args = ap.parse_args()
    device = pick_device()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    info = json.load(open(os.path.join(PODS, "pods_info.json")))
    cat_of = info["class_to_sc"]
    train, test = load_split("train"), load_split("test_dense")
    classes = sorted(train["label"].unique())
    cls_idx = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([cls_idx[l] for l in train["label"]])
    y_te = np.array([cls_idx[l] for l in test["label"]])
    cats = [cat_of[l] for l in test["label"]]
    cat_of_cls = np.array([cat_of[c] for c in classes])
    splits = list(test["scene_type"])
    tr_box, tr_mask = zip(*[crops(decode(b), mask_of(m)) for b, m in zip(train["image"], train["mask"])])
    te_box, te_mask = zip(*[crops(decode(b), mask_of(m)) for b, m in zip(test["image"], test["mask"])])
    print(f"{len(tr_box)} train, {len(te_box)} test crops, device={device}", flush=True)

    def evaluate(E_tr, E_te):
        P = np.stack([E_tr[y_tr == c].mean(0) for c in range(len(classes))])
        P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
        S_proto = E_te @ P.T
        S_all = E_te @ E_tr.T  # (n_test, n_train)
        S_max = np.stack([S_all[:, y_tr == c].max(1) for c in range(len(classes))], 1)
        out = {}
        for rule, S in (("prototype", S_proto), ("max_stored", S_max), ("max_of_both", np.maximum(S_proto, S_max))):
            pred = S.argmax(1)
            within = [int(np.where(cat_of_cls == cats[i], S[i], -9).argmax()) == y_te[i] for i in range(len(y_te))]
            out[rule] = {"top1": float((pred == y_te).mean()), "within20": float(np.mean(within)),
                         "distractors": float(np.mean([pred[i] == y_te[i] for i in range(len(y_te)) if splits[i] == "distractors"]))}
        return out

    results = {}
    for name in args.backbones:
        t0 = time.time()
        try:
            emb = Embedder(name, device, "cls")
        except Exception as e:
            print(f"skip {name}: {type(e).__name__}: {str(e)[:100]}", flush=True)
            continue
        E = {k: emb.embed(list(v), batch_size=32) for k, v in (("tr_box", tr_box), ("tr_mask", tr_mask), ("te_box", te_box), ("te_mask", te_mask))}
        ms = 1000 * (time.time() - t0) / sum(len(v) for v in E.values())
        r = {"ms_per_crop_incl_load": round(ms, 1)}
        for combo, (a, b) in {"box_enrol_box_search": ("tr_box", "te_box"), "mask_enrol_mask_search": ("tr_mask", "te_mask"),
                              "mask_enrol_box_search": ("tr_mask", "te_box")}.items():
            r[combo] = evaluate(E[a], E[b])
        results[name] = r
        for combo in ("box_enrol_box_search", "mask_enrol_mask_search", "mask_enrol_box_search"):
            m = r[combo]
            print(f"{name:28s} {combo:24s} " + "  ".join(f"{rule}: top1={v['top1']:.3f} within20={v['within20']:.3f} distr={v['distractors']:.2f}" for rule, v in m.items()), flush=True)
        del emb
        if device == "mps":
            torch.mps.empty_cache()

    json.dump(results, open(args.out, "w"), indent=1)
    print("\n| embedder | crops (enrol / search) | prototype top-1 | max over stored top-1 | max of both top-1 | within 20 (max of both) | distractor split (max of both) |")
    print("|---|---|---|---|---|---|---|")
    for name, r in results.items():
        for combo, label in (("box_enrol_box_search", "box / box"), ("mask_enrol_mask_search", "mask / mask"), ("mask_enrol_box_search", "mask / box")):
            m = r[combo]
            print(f"| {name} | {label} | {m['prototype']['top1']:.3f} | {m['max_stored']['top1']:.3f} | {m['max_of_both']['top1']:.3f} | {m['max_of_both']['within20']:.3f} | {m['max_of_both']['distractors']:.2f} |")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
