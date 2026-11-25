"""FastAPI transport for the single-user recognition prototype.

Start: python -m uvicorn ml.http_api:app --host 127.0.0.1 --port 8000 --workers 1
Settings: RECOGNITION_DB, RECOGNITION_EMBEDDER, RECOGNITION_DEVICE.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from io import BytesIO
import os
from pathlib import Path
from typing import Annotated, Callable
import warnings

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, StringConstraints

from ml.personal_identifier import PersonalIdentifier


Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100, pattern=r"^[^/]+$")]


@dataclass(frozen=True)
class Settings:
    db_path: str = "ml/data/http/items.db"
    embedder: str = "dinov2-small+siglip-base@0.85"
    device: str | None = None
    max_crops: int = 32
    max_file_bytes: int = 8 * 1024 * 1024
    max_batch_bytes: int = 32 * 1024 * 1024
    max_image_pixels: int = 16_000_000

    @classmethod
    def from_env(cls):
        return cls(db_path=os.getenv("RECOGNITION_DB", cls.db_path),
                   embedder=os.getenv("RECOGNITION_EMBEDDER", cls.embedder),
                   device=os.getenv("RECOGNITION_DEVICE") or None)


class ItemResponse(BaseModel):
    item_id: int
    label: str
    category: str | None
    threshold: float
    real_size_cm: float | None
    model_version: str
    example_count: int


class IdentificationResponse(BaseModel):
    label: str
    index: int | None
    score: float
    scores: list[float]
    threshold: float
    real_size_cm: float | None


class ConfirmationResponse(BaseModel):
    label: str
    added: bool
    example_count: int


class HealthResponse(BaseModel):
    status: str
    embedder: str
    device: str


def _item(identifier, label):
    try:
        return identifier.store.get(label)
    except KeyError:
        raise HTTPException(404, f"Item '{label}' is not enrolled.") from None
    except ValueError:
        raise HTTPException(409, "This item uses a different encoder. Re-enroll it with PUT /items/{label}.") from None


def _item_response(identifier, label):
    item = _item(identifier, label)
    return ItemResponse(item_id=item.item_id, label=item.label, category=item.category,
                        threshold=item.threshold, real_size_cm=item.real_size_cm,
                        model_version=identifier.embedder_name, example_count=len(item.stored))


def _decode_image(data: bytes, settings: Settings, *, mask=False):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as original:
                if original.format not in {"JPEG", "PNG"} or getattr(original, "n_frames", 1) != 1:
                    raise HTTPException(415, "Upload a single-frame JPEG or PNG image.")
                if original.width * original.height > settings.max_image_pixels:
                    raise HTTPException(413, "An image exceeds the pixel limit.")
                image = ImageOps.exif_transpose(original).convert("L" if mask else "RGB")
                image.load()
                return image
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        raise HTTPException(413, "An image exceeds the pixel limit.") from None
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "An upload could not be decoded as an image.") from None


def _decode_batch(images, masks, settings):
    crops = [_decode_image(data, settings) for data in images]
    decoded_masks = [_decode_image(data, settings, mask=True) for data in masks] if masks else None
    if decoded_masks and any(c.size != m.size for c, m in zip(crops, decoded_masks)):
        raise HTTPException(422, "Every mask must have the same dimensions as its corresponding crop.")
    return crops, decoded_masks


async def _read_batch(crops, masks, settings, *, required=False):
    crops, masks = crops or [], masks or []
    if required and not crops:
        raise HTTPException(422, "Provide at least one crop.")
    if len(crops) > settings.max_crops:
        raise HTTPException(413, f"At most {settings.max_crops} crops are allowed per request.")
    if masks and len(masks) != len(crops):
        raise HTTPException(422, "Provide one mask per crop, in the same order, or omit masks entirely.")
    payloads, total = [], 0
    try:
        for upload in crops + masks:
            data = await upload.read(settings.max_file_bytes + 1)
            if len(data) > settings.max_file_bytes:
                raise HTTPException(413, f"An uploaded file exceeds the {settings.max_file_bytes}-byte limit.")
            total += len(data)
            if total > settings.max_batch_bytes:
                raise HTTPException(413, "The uploaded images exceed the batch byte limit.")
            payloads.append(data)
    finally:
        for upload in crops + masks:
            await upload.close()
    return payloads[:len(crops)], payloads[len(crops):]


class RecognitionWorker:
    """Owns the model and SQLite connection on one thread; HTTP handlers remain async."""

    def __init__(self, settings, identifier_factory):
        self.settings = settings
        self.factory = identifier_factory
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recognition")
        self.identifier = None

    async def run(self, function, *args, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(self.executor, partial(function, *args, **kwargs))

    def start(self):
        Path(self.settings.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.identifier = self.factory(self.settings.db_path, embedder=self.settings.embedder,
                                       device=self.settings.device)
        return self.identifier.device

    def close(self):
        if self.identifier is not None:
            self.identifier.store.con.close()
            self.identifier = None

    def list_items(self):
        return [_item_response(self.identifier, label) for label in self.identifier.items()]

    def enroll(self, label, images, masks, category, threshold, real_size_cm, *, replace=False):
        if not replace and label in self.identifier.items():
            raise HTTPException(409, "Item already exists. Use PUT /items/{label} to replace its enrollment.")
        crops, decoded_masks = _decode_batch(images, masks, self.settings)
        self.identifier.enroll(label, crops, masks=decoded_masks, category=category,
                               threshold=threshold, real_size_cm=real_size_cm)
        return _item_response(self.identifier, label)

    def identify(self, label, images, masks):
        _item(self.identifier, label)
        crops, decoded_masks = _decode_batch(images, masks, self.settings)
        # Recompute each batch: detector track IDs can be reused or change appearance.
        return IdentificationResponse(label=label, **self.identifier.identify(label, crops, masks=decoded_masks))

    def confirm(self, label, images, masks):
        _item(self.identifier, label)
        crops, decoded_masks = _decode_batch(images, masks, self.settings)
        added = self.identifier.confirm(label, crops[0], decoded_masks[0] if decoded_masks else None)
        return ConfirmationResponse(label=label, added=added,
                                    example_count=len(_item(self.identifier, label).stored))

    def delete(self, label):
        if not self.identifier.store.delete(label):
            raise HTTPException(404, f"Item '{label}' is not enrolled.")


def create_app(settings: Settings | None = None, *, identifier_factory: Callable = PersonalIdentifier):
    """Factory allows HTTP tests to use a deterministic encoder instead of downloading weights."""
    @asynccontextmanager
    async def lifespan(app):
        config = settings or Settings.from_env()
        worker = RecognitionWorker(config, identifier_factory)
        try:
            device = await worker.run(worker.start)
            app.state.worker = worker
            app.state.settings = config
            app.state.device = device
            yield
        finally:
            await worker.run(worker.close)
            worker.executor.shutdown(wait=True)

    app = FastAPI(title="Personal Item Recognition API", version="1.0.0",
                  description="One-user prototype. Upload crops supplied by perception; scores are similarities, not probabilities.",
                  lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request):
        return HealthResponse(status="ready", embedder=request.app.state.settings.embedder,
                              device=request.app.state.device)

    @app.get("/items", response_model=list[ItemResponse])
    async def list_items(request: Request):
        worker = request.app.state.worker
        return await worker.run(worker.list_items)

    @app.get("/items/{label}", response_model=ItemResponse)
    async def get_item(label: Label, request: Request):
        worker = request.app.state.worker
        return await worker.run(_item_response, worker.identifier, label)

    @app.post("/items", response_model=ItemResponse, status_code=201)
    async def enroll(request: Request, label: Annotated[Label, Form()],
                     crops: Annotated[list[UploadFile], File()],
                     masks: Annotated[list[UploadFile] | None, File()] = None,
                     category: Annotated[str | None, Form(max_length=100)] = None,
                     threshold: Annotated[float | None, Form(ge=-1, le=1, allow_inf_nan=False)] = None,
                     real_size_cm: Annotated[float | None, Form(gt=0, allow_inf_nan=False)] = None):
        worker = request.app.state.worker
        images, mask_bytes = await _read_batch(crops, masks, worker.settings, required=True)
        return await worker.run(worker.enroll, label, images, mask_bytes, category, threshold, real_size_cm)

    @app.put("/items/{label}", response_model=ItemResponse)
    async def replace_item(label: Label, request: Request,
                           crops: Annotated[list[UploadFile], File()],
                           masks: Annotated[list[UploadFile] | None, File()] = None,
                           category: Annotated[str | None, Form(max_length=100)] = None,
                           threshold: Annotated[float | None, Form(ge=-1, le=1, allow_inf_nan=False)] = None,
                           real_size_cm: Annotated[float | None, Form(gt=0, allow_inf_nan=False)] = None):
        worker = request.app.state.worker
        images, mask_bytes = await _read_batch(crops, masks, worker.settings, required=True)
        return await worker.run(worker.enroll, label, images, mask_bytes, category, threshold, real_size_cm, replace=True)

    @app.post("/items/{label}/identify", response_model=IdentificationResponse)
    async def identify(label: Label, request: Request,
                       crops: Annotated[list[UploadFile] | None, File()] = None,
                       masks: Annotated[list[UploadFile] | None, File()] = None):
        worker = request.app.state.worker
        images, mask_bytes = await _read_batch(crops, masks, worker.settings)
        return await worker.run(worker.identify, label, images, mask_bytes)

    @app.post("/items/{label}/confirm", response_model=ConfirmationResponse)
    async def confirm(label: Label, request: Request, crop: Annotated[UploadFile, File()],
                      mask: Annotated[UploadFile | None, File()] = None):
        worker = request.app.state.worker
        images, mask_bytes = await _read_batch([crop], [mask] if mask else None, worker.settings, required=True)
        return await worker.run(worker.confirm, label, images, mask_bytes)

    @app.delete("/items/{label}", status_code=204)
    async def delete_item(label: Label, request: Request):
        worker = request.app.state.worker
        await worker.run(worker.delete, label)
        return Response(status_code=204)

    return app


app = create_app()
