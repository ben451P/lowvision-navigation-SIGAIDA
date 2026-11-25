#!/usr/bin/env python
"""Compare prototype matching, trained heads, MobileNetV3 fine-tuning, and
partial DINOv2 fine-tuning on three enrollment photos per PODS object.

Training uses only enrollment images plus augmentation. Default evaluation uses
ground-truth box crops; optional --boxes adds externally supplied boxes.
This experiment reports scores; it does not install trained weights in the stage.
Run: python -m ml.finetune_pods --methods proto probe_raw probe_aug
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from ml.embeddings import Embedder, pick_device
from ml.images import box_crop
from ml.pods import PODS, decode, load_split, mask_box

HERE = os.path.dirname(os.path.abspath(__file__))
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# ----------------------------------------------------------------------------- augmentation
def _decode_mask(b) -> Image.Image:
    return Image.open(io.BytesIO(b["bytes"])).convert("L").point(lambda v: 255 if v > 127 else 0)


def _random_bg(bg_bytes, W, H, rng: random.Random) -> Image.Image:
    bg = decode(bg_bytes)
    bw, bh = bg.size
    s = max(W / bw, H / bh, 0.3)
    bg = bg.resize((max(W, int(bw * s)), max(H, int(bh * s))), Image.BILINEAR)
    x = rng.randint(0, bg.size[0] - W)
    y = rng.randint(0, bg.size[1] - H)
    return bg.crop((x, y, x + W, y + H))


def augment(img: Image.Image, mask: Image.Image, bg_pool: list, rng: random.Random) -> Image.Image:
    """One augmented crop of the object. Mimics distance, angle, lighting, blur, occlusion and other scenes."""
    x0, y0, x1, y1 = mask.getbbox()
    w, h = x1 - x0, y1 - y0
    if rng.random() < 0.6:  # copy-paste the masked object into a random crop of another enrollment photo
        obj = img.crop((x0, y0, x1, y1))
        m = mask.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(1.5))
        scale = rng.uniform(1.3, 2.4)
        W, H = int(w * scale), int(h * scale)
        canvas = _random_bg(bg_pool[rng.randrange(len(bg_pool))], W, H, rng)
        ox, oy = rng.randint(0, W - w), rng.randint(0, H - h)
        canvas.paste(obj, (ox, oy), m)
        img, box = canvas, (ox, oy, ox + w, oy + h)
    else:
        box = (x0, y0, x1, y1)
    # jittered crop around the object
    s = rng.uniform(0.95, 1.6)
    cw, ch = w * s, h * s
    cx = (box[0] + box[2]) / 2 + rng.uniform(-0.15, 0.15) * w
    cy = (box[1] + box[3]) / 2 + rng.uniform(-0.15, 0.15) * h
    crop = img.crop((int(cx - cw / 2), int(cy - ch / 2), int(cx + cw / 2), int(cy + ch / 2)))
    if rng.random() < 0.7:
        crop = crop.rotate(rng.uniform(-25, 25), resample=Image.BILINEAR, expand=False)
    if rng.random() < 0.5:
        crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
    crop = ImageEnhance.Brightness(crop).enhance(rng.uniform(0.5, 1.4))
    crop = ImageEnhance.Contrast(crop).enhance(rng.uniform(0.7, 1.3))
    crop = ImageEnhance.Color(crop).enhance(rng.uniform(0.6, 1.4))
    if rng.random() < 0.3:
        crop = crop.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.5)))
    if rng.random() < 0.3:  # looks far away
        px = rng.randint(48, 140)
        crop = crop.resize((px, px), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
    if rng.random() < 0.3:  # partly hidden
        d = ImageDraw.Draw(crop)
        cw2, ch2 = crop.size
        bw, bh = int(cw2 * rng.uniform(0.2, 0.5)), int(ch2 * rng.uniform(0.2, 0.5))
        bx, by = rng.randint(0, cw2 - bw), rng.randint(0, ch2 - bh)
        d.rectangle([bx, by, bx + bw, by + bh], fill=tuple(rng.randint(40, 200) for _ in range(3)))
    return crop


def to_tensor(im: Image.Image, size: int = 224) -> torch.Tensor:
    im = im.convert("RGB").resize((size, size), Image.BILINEAR)
    t = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
    return (t - IMNET_MEAN) / IMNET_STD


class AugDataset(torch.utils.data.Dataset):
    """On-the-fly augmented crops. Holds JPEG bytes only, so DataLoader workers stay light."""

    def __init__(self, img_bytes, mask_bytes, labels, per_image: int, seed: int = 0):
        self.img_bytes, self.mask_bytes, self.labels = img_bytes, mask_bytes, labels
        self.per_image, self.seed = per_image, seed

    def __len__(self):
        return len(self.img_bytes) * self.per_image

    def __getitem__(self, i):
        k = i % len(self.img_bytes)
        rng = random.Random(self.seed * 1_000_003 + i)
        img, mask = decode(self.img_bytes[k]), _decode_mask(self.mask_bytes[k])
        crop = augment(img, mask, self.img_bytes, rng)
        return to_tensor(crop), self.labels[k]


# ----------------------------------------------------------------------------- metrics
def score(S: np.ndarray, y: np.ndarray, cats: list[str], cat_of_cls: np.ndarray, splits: list[str]) -> dict:
    pred = S.argmax(1)
    within = []
    for i in range(len(y)):
        s = np.where(cat_of_cls == cats[i], S[i], -1e9)
        within.append(int(s.argmax()) == y[i])
    per_split = {sp: float(np.mean([pred[i] == y[i] for i in range(len(y)) if splits[i] == sp])) for sp in sorted(set(splits))}
    return {"top1_100": float((pred == y).mean()), "top1_within_20": float(np.mean(within)), "per_split": per_split}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["proto", "probe_raw", "probe_aug", "mnv3_ft", "dino_ft"])
    ap.add_argument("--aug-per-image", type=int, default=30, help="augmented crops per enrollment photo for the probe")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--per-epoch", type=int, default=20, help="augmented crops per enrollment photo per epoch")
    ap.add_argument("--embedder", default="dinov2-small+siglip-base")
    ap.add_argument("--boxes", default=None, help="optional supplied boxes: {image_index: {text_box: [x0,y0,x1,y1]}}")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs", "finetune_pods.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or pick_device()
    torch.manual_seed(0)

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
    supplied = json.load(open(args.boxes)) if args.boxes else None
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"{len(train)} train, {len(test)} test, {len(classes)} objects, device={device}", flush=True)

    # crops
    tr_imgs = [decode(b) for b in train["image"]]
    tr_masks = [_decode_mask(b) for b in train["mask"]]
    tr_crops = [box_crop(im, m.getbbox(), pad=0.1) for im, m in zip(tr_imgs, tr_masks)]
    te_imgs = [decode(b) for b in test["image"]]
    te_oracle = [box_crop(im, mask_box(m), pad=0.1) for im, m in zip(te_imgs, test["mask"])]
    evalsets = {"oracle_crop": te_oracle}
    if supplied is not None:
        boxes = [supplied.get(str(i), {}).get("text_box") for i in range(len(te_imgs))]
        if any(box is None for box in boxes):
            raise ValueError("The supplied boxes must cover every test image; missing boxes cannot be replaced by full frames.")
        evalsets["supplied_crop"] = [box_crop(im, box, pad=0.1) for im, box in zip(te_imgs, boxes)]

    results = {}

    def report(name, S_by_set, secs):
        r = {"train_seconds": round(secs, 1)}
        for k, S in S_by_set.items():
            r[k] = score(S, y_te, cats, cat_of_cls, splits)
            m = r[k]
            print(f"{name:10s} {k:16s} top1/100={m['top1_100']:.3f} within-20={m['top1_within_20']:.3f} "
                  + " ".join(f"{s}={v:.2f}" for s, v in m["per_split"].items()) + f"  (train {secs:.0f}s)", flush=True)
        results[name] = r
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)  # Keep completed methods if a later training run fails.

    # ---------------- frozen-feature methods
    if any(m in args.methods for m in ("proto", "probe_raw", "probe_aug")):
        emb = Embedder(args.embedder, device, "cls")
        t0 = time.time()
        E_tr = emb.embed(tr_crops)
        E_te = {k: emb.embed(v) for k, v in evalsets.items()}
        print(f"embedded train + test in {time.time() - t0:.0f}s", flush=True)
        if "proto" in args.methods:
            t0 = time.time()
            P = np.stack([E_tr[y_tr == c].mean(0) for c in range(len(classes))])
            P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
            report("proto", {k: E @ P.T for k, E in E_te.items()}, time.time() - t0)
        from sklearn.linear_model import LogisticRegression

        if "probe_raw" in args.methods:
            t0 = time.time()
            clf = LogisticRegression(C=5.0, max_iter=3000).fit(E_tr, y_tr)
            report("probe_raw", {k: clf.decision_function(E) for k, E in E_te.items()}, time.time() - t0)
        if "probe_aug" in args.methods:
            t0 = time.time()
            rng = random.Random(0)
            aug_crops, aug_y = list(tr_crops), list(y_tr)
            img_bytes = list(train["image"])
            for k in range(len(tr_imgs)):
                for _ in range(args.aug_per_image):
                    aug_crops.append(augment(tr_imgs[k], tr_masks[k], img_bytes, rng))
                    aug_y.append(y_tr[k])
            E_aug = emb.embed(aug_crops, batch_size=32)
            clf = LogisticRegression(C=5.0, max_iter=3000).fit(E_aug, np.array(aug_y))
            report("probe_aug", {k: clf.decision_function(E) for k, E in E_te.items()}, time.time() - t0)
        del emb
        if device == "mps":
            torch.mps.empty_cache()

    # ---------------- trained small models
    def train_loop(model, params, epochs, lr_groups, name, forward):
        ds = AugDataset(list(train["image"]), list(train["mask"]), y_tr.tolist(), per_image=args.per_epoch, seed=0)
        dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, num_workers=args.workers, persistent_workers=args.workers > 0, drop_last=True)
        opt = torch.optim.AdamW(lr_groups, weight_decay=0.05)
        steps = epochs * len(dl)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in lr_groups], total_steps=steps, pct_start=0.1)
        model.train()
        t0 = time.time()
        for ep in range(epochs):
            ds.seed = ep
            tot, n = 0.0, 0
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                loss = F.cross_entropy(forward(xb), yb, label_smoothing=0.1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(yb)
                n += len(yb)
            print(f"  {name} epoch {ep + 1}/{epochs} loss={tot / n:.3f} ({time.time() - t0:.0f}s)", flush=True)
        model.eval()
        return time.time() - t0

    @torch.no_grad()
    def logits_for(crops, forward, bs=64):
        out = []
        for i in range(0, len(crops), bs):
            xb = torch.stack([to_tensor(c) for c in crops[i : i + bs]]).to(device)
            out.append(forward(xb).float().cpu().numpy())
        return np.concatenate(out)

    if "mnv3_ft" in args.methods:
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
        model.to(device)
        head = list(model.classifier[-1].parameters())
        body = [p for n, p in model.named_parameters() if not n.startswith("classifier.3")]
        secs = train_loop(model, None, args.epochs, [{"params": body, "lr": 4e-4}, {"params": head, "lr": 4e-3}], "mnv3", model)
        report("mnv3_ft", {k: logits_for(v, model) for k, v in evalsets.items()}, secs)
        del model

    if "dino_ft" in args.methods:
        from transformers import Dinov2Model

        backbone = Dinov2Model.from_pretrained("facebook/dinov2-small").to(device)
        for p in backbone.parameters():
            p.requires_grad = False
        n_layers = len(backbone.encoder.layer)
        trainable = []
        for blk in backbone.encoder.layer[n_layers - 3 :]:
            for p in blk.parameters():
                p.requires_grad = True
                trainable.append(p)
        for p in backbone.layernorm.parameters():
            p.requires_grad = True
            trainable.append(p)

        class CosineHead(nn.Module):
            def __init__(self, dim, n, scale=20.0):
                super().__init__()
                self.w = nn.Parameter(torch.randn(n, dim) * 0.02)
                self.scale = scale

            def forward(self, f):
                return self.scale * F.normalize(f, dim=-1) @ F.normalize(self.w, dim=-1).T

        head = CosineHead(backbone.config.hidden_size, len(classes)).to(device)

        def feats(xb):
            return backbone(pixel_values=xb).last_hidden_state[:, 0]

        with torch.no_grad():  # weight imprinting: start the head from the 3-shot prototypes
            backbone.eval()
            Ftr = logits_for(tr_crops, feats)
            P = np.stack([Ftr[y_tr == c].mean(0) for c in range(len(classes))])
            head.w.copy_(torch.from_numpy(P).to(device))
        report("dino_imprint", {k: logits_for(v, lambda xb: head(feats(xb))) for k, v in evalsets.items()}, 0.0)
        fwd = lambda xb: head(feats(xb))  # noqa: E731
        secs = train_loop(backbone, None, max(4, args.epochs // 2), [{"params": trainable, "lr": 2e-5}, {"params": list(head.parameters()), "lr": 2e-3}], "dino", fwd)
        head.eval()
        report("dino_ft", {k: logits_for(v, fwd) for k, v in evalsets.items()}, secs)

    json.dump(results, open(args.out, "w"), indent=1)
    print("\n| method | crop source | train time | top-1 of 100 | within 20 look-alikes |")
    print("|---|---|---|---|---|")
    for name, result in results.items():
        for crop_source, metrics in result.items():
            if crop_source == "train_seconds":
                continue
            print(f"| {name} | {crop_source} | {result['train_seconds']:.0f} s | {metrics['top1_100']:.3f} | {metrics['top1_within_20']:.3f} |")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
