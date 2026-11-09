#!/usr/bin/env python
"""Simulate perception handing over K crops of one category using PODS.

Rank-1 measures the selected crop when the item is present. The legacy recall
field measures threshold acceptance of a present set, even if its winning crop
is wrong; it is not correct-identification recall. Thresholds are selected on the
same absent sets used for evaluation. See docs/results.md for limitations.
Run: python -m ml.eval_identify_crops --k 5 --backbones siglip-base
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch

from ml.embeddings import Embedder, pick_device
from ml.metrics import auc
from ml.pods import PODS, decode, load_split, decode_mask as mask_of, paired_crops as crops

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "outputs")


def embed_cached(name, kind, ims, device):
    path = os.path.join(CACHE, f"cache_pods_{name.replace('+', '_')}_{kind}.npy")
    if os.path.exists(path):
        return np.load(path)
    emb = Embedder(name, device, "cls")
    E = emb.embed(ims, batch_size=32)
    np.save(path, E)
    del emb
    if device == "mps":
        torch.mps.empty_cache()
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["dinov2-small", "mobileclip-s0", "siglip-base", "dinov2-small+siglip-base", "dinov2-small+mobileclip-s0"])
    ap.add_argument("--k", type=int, default=5, help="crops per hand-off (1 target + K-1 look-alikes)")
    ap.add_argument("--sets-per-item", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "outputs", "identify_crops.json"))
    args = ap.parse_args()
    device = pick_device()
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    info = json.load(open(os.path.join(PODS, "pods_info.json")))
    cat_of = info["class_to_sc"]
    train, test = load_split("train"), load_split("test_dense")
    classes = sorted(train["label"].unique())
    if args.k < 2 or args.sets_per_item < 1:
        ap.error("Use at least two candidate crops and one set per item.")
    cls_idx = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([cls_idx[l] for l in train["label"]])
    y_te = np.array([cls_idx[l] for l in test["label"]])
    cat_cls = [cat_of[c] for c in classes]
    tr = [crops(decode(b), mask_of(m)) for b, m in zip(train["image"], train["mask"])]
    te = [crops(decode(b), mask_of(m)) for b, m in zip(test["image"], test["mask"])]
    print(f"{len(tr)} enrolment crops, {len(te)} test crops, K={args.k}, device={device}", flush=True)

    results = {}
    for name in args.backbones:
        results[name] = {}
        for kind, ki in (("box", 0), ("mask", 1)):
            # Compare every model and crop treatment on exactly the same candidate sets.
            rng = random.Random(args.seed)
            E_tr = embed_cached(name, f"train_{kind}", [c[ki] for c in tr], device)
            E_te = embed_cached(name, f"test_{kind}", [c[ki] for c in te], device)
            # per-item score for every test crop: max(cosine to prototype, max over the 3 stored)
            P = np.stack([E_tr[y_tr == c].mean(0) for c in range(len(classes))])
            P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
            S_all = E_te @ E_tr.T
            S = np.maximum(E_te @ P.T, np.stack([S_all[:, y_tr == c].max(1) for c in range(len(classes))], 1))  # (n_test, n_items)
            rank1, present, absent = [], [], []
            for item in range(len(classes)):
                own = np.where(y_te == item)[0]
                others = np.where((y_te != item) & (np.array([cat_cls[c] for c in y_te]) == cat_cls[item]))[0]
                for _ in range(args.sets_per_item):
                    t = rng.choice(list(own))
                    distract = rng.sample(list(others), args.k - 1)
                    cand = [t] + distract
                    sc = S[cand, item]
                    rank1.append(int(sc.argmax()) == 0)
                    present.append(float(sc.max()))
                    absent.append(float(S[rng.sample(list(others), args.k), item].max()))
            present, absent = np.array(present), np.array(absent)
            thr = float(np.percentile(absent, 95))
            r = {"rank1": float(np.mean(rank1)), "auc_present_vs_absent": auc(present, absent),
                 "recall_at_5pct_fa": float((present >= thr).mean()), "threshold_at_5pct_fa": thr,
                 "correct_recall_at_5pct_fa": float((np.asarray(rank1) & (present >= thr)).mean()),
                 "present_score": float(present.mean()), "absent_score": float(absent.mean())}
            results[name][kind] = r
            print(f"{name:28s} {kind:4s} crops  rank-1={r['rank1']:.3f}  AUC={r['auc_present_vs_absent']:.3f}  "
                  f"correct-recall@5%FA={r['correct_recall_at_5pct_fa']:.3f} (thr {thr:.2f})  present/absent={present.mean():.2f}/{absent.mean():.2f}", flush=True)

    json.dump(results, open(args.out, "w"), indent=1)
    print(f"\n| embedder | crops | picks the right crop of {args.k} | AUC present vs absent | correct recall @5% FA (threshold) |")
    print("|---|---|---|---|---|")
    for name, r in results.items():
        for kind in ("box", "mask"):
            m = r[kind]
            print(f"| {name} | {kind} | {m['rank1']:.3f} | {m['auc_present_vs_absent']:.3f} | {m['correct_recall_at_5pct_fa']:.3f} ({m['threshold_at_5pct_fa']:.2f}) |")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
