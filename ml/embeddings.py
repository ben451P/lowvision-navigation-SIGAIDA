"""Pretrained image encoders and weighted combinations used by the recognition stage.

The output is one normalized vector per image. See docs/results.md for the tested choices.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

BACKBONES = {
    # name: (hf id, family)
    "dinov2-small": ("facebook/dinov2-small", "dino"),
    "dinov2-base": ("facebook/dinov2-base", "dino"),
    "dinov2-large": ("facebook/dinov2-large", "dino"),
    "dinov3-vits16": ("facebook/dinov3-vits16-pretrain-lvd1689m", "dino"),
    "dinov3-vitb16": ("facebook/dinov3-vitb16-pretrain-lvd1689m", "dino"),
    "siglip-base": ("google/siglip-base-patch16-224", "siglip"),
    "siglip2-base": ("google/siglip2-base-patch16-224", "siglip"),
    # larger, cloud-sized options (same families)
    "siglip-large-384": ("google/siglip-large-patch16-384", "siglip"),
    "siglip2-large-512": ("google/siglip2-large-patch16-512", "siglip"),
    "siglip2-so400m-512": ("google/siglip2-so400m-patch16-512", "siglip"),
    "clip-vit-l14-336": ("openai/clip-vit-large-patch14-336", "clip"),
    "clip-vit-b16": ("openai/clip-vit-base-patch16", "clip"),
    # MobileCLIP image towers via timm (Apple, Apache-2.0): the phone-sized text-aligned option
    "mobileclip-s0": ("fastvit_mci0.apple_mclip", "timm"),
    "mobileclip2-s0": ("fastvit_mci0.apple_mclip2_dfndr2b", "timm"),
}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Embedder:
    """One backbone, or an ensemble "a+b": L2-normalised embeddings concatenated and rescaled, so the cosine
    of the ensemble is the mean of the per-model cosines."""

    def __init__(self, name: str, device: str, pooling: str = "cls"):
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        if "+" in name:
            # "a+b" = equal weights; "a+b@0.85" = weight 0.85 on b (cosine = weighted mean of the two cosines)
            self.name, self.family, self.pooling, self.device = name, "ensemble", pooling, device
            spec, _, w = name.partition("@")
            parts = spec.split("+")
            if w:
                wb = float(w)
                self.weights = [np.sqrt((1 - wb) / max(1, len(parts) - 1))] * (len(parts) - 1) + [np.sqrt(wb)]
            else:
                self.weights = [1 / np.sqrt(len(parts))] * len(parts)
            self.parts = [Embedder(n, device, pooling) for n in parts]
            return
        hf_id, family = BACKBONES[name]
        self.name, self.family, self.pooling, self.device = name, family, pooling, device
        if family == "dino":
            self.proc = AutoImageProcessor.from_pretrained(hf_id)
            self.model = AutoModel.from_pretrained(hf_id)
        elif family == "timm":
            import timm

            self.model = timm.create_model(hf_id, pretrained=True)
            cfg = timm.data.resolve_data_config({}, model=self.model)
            self.proc = timm.data.create_transform(**cfg, is_training=False)
        else:
            self.proc = AutoProcessor.from_pretrained(hf_id)
            self.model = AutoModel.from_pretrained(hf_id)
        self.model.to(device).eval()

    @torch.no_grad()
    def embed(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        if self.family == "ensemble":
            parts = [w * e.embed(images, batch_size) for w, e in zip(self.weights, self.parts)]
            return np.concatenate(parts, axis=1)
        out = []
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            if self.family == "dino":
                inputs = self.proc(images=batch, return_tensors="pt").to(self.device)
                hs = self.model(**inputs).last_hidden_state  # (B, 1+R+N, D); DINOv3 has register tokens
                cls = hs[:, 0]
                n_special = 1 + getattr(self.model.config, "num_register_tokens", 0)
                patches = hs[:, n_special:]
                if self.pooling == "cls":
                    feats = cls
                elif self.pooling == "mean":
                    feats = patches.mean(1)
                elif self.pooling == "cls+mean":
                    feats = torch.cat([cls, patches.mean(1)], dim=-1)
                elif self.pooling == "gem":  # generalised mean pooling, p=3, common in retrieval
                    feats = patches.clamp(min=1e-6).pow(3).mean(1).pow(1 / 3)
                else:
                    raise ValueError(self.pooling)
            elif self.family == "timm":  # MobileCLIP: the model's own 512-d CLIP-space output
                x = torch.stack([self.proc(im.convert("RGB")) for im in batch]).to(self.device)
                feats = self.model(x)
            else:  # siglip / clip: use the projected image features
                inputs = self.proc(images=batch, return_tensors="pt").to(self.device)
                feats = self.model.get_image_features(**inputs)
                if not torch.is_tensor(feats):
                    feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
            feats = torch.nn.functional.normalize(feats.float(), dim=-1)
            out.append(feats.cpu().numpy())
        return np.concatenate(out, 0)
