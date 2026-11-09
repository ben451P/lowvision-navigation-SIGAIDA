"""Pretrained image (and text) embedders that turn an object crop into a unit-length vector."""

from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image

MODELS = {
    "dinov2-small": {"kind": "dino", "repo": "facebook/dinov2-small"},
    "dinov2-base": {"kind": "dino", "repo": "facebook/dinov2-base"},
    "siglip-base": {"kind": "siglip", "repo": "google/siglip-base-patch16-224"},
    "mobileclip2-s0": {"kind": "openclip", "arch": "MobileCLIP2-S0", "pretrained": "dfndr2b"},
}


def pick_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _unit(x: torch.Tensor) -> np.ndarray:
    return torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy().astype(np.float32)


def _as_tensor(out) -> torch.Tensor:
    # transformers 5 returns output objects from get_*_features instead of plain tensors.
    if torch.is_tensor(out):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        value = getattr(out, attr, None)
        if value is not None:
            return value
    return out[0]


class Embedder:
    name: str
    supports_text = False

    def _embed_batch(self, images: list[Image.Image]) -> np.ndarray:
        raise NotImplementedError

    def embed_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        images = [im.convert("RGB") for im in images]
        chunks = [self._embed_batch(images[i:i + batch_size]) for i in range(0, len(images), batch_size)]
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError(f"{self.name} has no text encoder")

    def latency_ms(self, runs: int = 20) -> float:
        """Average single-image time on this computer (not a phone benchmark)."""
        image = Image.new("RGB", (224, 224), (120, 110, 100))
        self.embed_images([image])
        if self.device == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            self.embed_images([image])
        if self.device == "mps":
            torch.mps.synchronize()
        return (time.perf_counter() - start) / runs * 1000


class DinoEmbedder(Embedder):
    def __init__(self, name: str, repo: str, device: str):
        from transformers import AutoImageProcessor, AutoModel

        self.name, self.device = name, device
        self.processor = AutoImageProcessor.from_pretrained(repo)
        self.model = AutoModel.from_pretrained(repo).to(device).eval()
        self.dim = self.model.config.hidden_size
        self.params_m = sum(p.numel() for p in self.model.parameters()) / 1e6

    @torch.no_grad()
    def _embed_batch(self, images):
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return _unit(self.model(**inputs).last_hidden_state[:, 0])


class SiglipEmbedder(Embedder):
    supports_text = True

    def __init__(self, name: str, repo: str, device: str):
        from transformers import AutoModel, AutoProcessor

        self.name, self.device = name, device
        self.processor = AutoProcessor.from_pretrained(repo)
        self.model = AutoModel.from_pretrained(repo).to(device).eval()
        self.dim = self.model.config.vision_config.hidden_size
        self.params_m = sum(p.numel() for p in self.model.vision_model.parameters()) / 1e6

    @torch.no_grad()
    def _embed_batch(self, images):
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return _unit(_as_tensor(self.model.get_image_features(**inputs)))

    @torch.no_grad()
    def embed_texts(self, texts):
        inputs = self.processor(text=texts, padding="max_length", return_tensors="pt").to(self.device)
        return _unit(_as_tensor(self.model.get_text_features(**inputs)))


class OpenClipEmbedder(Embedder):
    supports_text = True

    def __init__(self, name: str, arch: str, pretrained: str, device: str):
        import open_clip

        self.name, self.device = name, device
        model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.model = model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.params_m = sum(p.numel() for p in self.model.visual.parameters()) / 1e6
        with torch.no_grad():
            probe = self.preprocess(Image.new("RGB", (224, 224))).unsqueeze(0).to(device)
            self.dim = self.model.encode_image(probe).shape[-1]

    @torch.no_grad()
    def _embed_batch(self, images):
        batch = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        return _unit(self.model.encode_image(batch))

    @torch.no_grad()
    def embed_texts(self, texts):
        return _unit(self.model.encode_text(self.tokenizer(texts).to(self.device)))


def make_embedder(name: str, device: str | None = None) -> Embedder:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {', '.join(MODELS)}")
    spec, device = MODELS[name], pick_device(device)
    if spec["kind"] == "dino":
        return DinoEmbedder(name, spec["repo"], device)
    if spec["kind"] == "siglip":
        return SiglipEmbedder(name, spec["repo"], device)
    return OpenClipEmbedder(name, spec["arch"], spec["pretrained"], device)
