"""Vision Lab endpoints. They do not store trajectories or create attempts."""

import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import ConfigDict, Field

from .evaluation_view import plot_bytes, read_evaluation
from .explainability import architecture, cnn_input, input_payload, inspect_tensor, predict_tensor
from .model import CLASS_NAMES
from .preprocessing import CanvasDimensions, TrajectoryPoint
from .robustness_lab import MAX_POINTS, Perturbation, perturb_trajectory, sample_trajectory
from .scoring import assess_drawing

MAX_BODY_BYTES = 512_000
LAB_POST_PATHS = {"/api/vision/inspect", "/api/vision/compare"}


class LabBodyLimit:
    """Bound request bytes before FastAPI deserializes JSON, including chunked bodies."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in LAB_POST_PATHS or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        chunks, size = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                return await JSONResponse({"detail": "Vision Lab request exceeds 512 KB."}, status_code=413)(scope, receive, send)
            if chunk:
                chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        served = False

        async def replay():
            nonlocal served
            if served:
                return await receive()
            served = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)


class LabLimiter:
    def __init__(self, calls=12, window_seconds=15, concurrent=2):
        self.calls, self.window = calls, window_seconds
        self.visitors = OrderedDict()
        self.lock = Lock()
        self.slots = BoundedSemaphore(concurrent)

    @contextmanager
    def slot(self, request):
        host = request.client.host if request.client else "local"
        with self.lock:
            now = time.monotonic()
            recent = self.visitors.get(host, deque())
            while recent and recent[0] <= now - self.window:
                recent.popleft()
            if len(recent) >= self.calls or not self.slots.acquire(blocking=False):
                raise HTTPException(status_code=429, detail="Vision Lab is busy. Wait a moment before running another inspection.",
                                    headers={"Retry-After": str(self.window)})
            recent.append(now)
            self.visitors[host] = recent
            self.visitors.move_to_end(host)
            if len(self.visitors) > 512:
                self.visitors.popitem(last=False)
        try:
            yield
        finally:
            self.slots.release()


lab_limiter = LabLimiter()


class LabDrawing(CanvasDimensions):
    model_config = ConfigDict(extra="forbid")
    canvas_width: float = Field(default=500, ge=1, le=8192)
    canvas_height: float = Field(default=300, ge=1, le=8192)
    item_type: Literal["LETTER", "SHAPE"]
    item_label: str = Field(min_length=1, max_length=32)
    source: Literal["reference", "trajectory"] = "reference"
    trajectory: list[TrajectoryPoint] = Field(default_factory=list, max_length=MAX_POINTS)


class InspectRequest(LabDrawing):
    layer: str = Field(default="features.0", max_length=24)
    saliency: Literal["none", "predicted", "target", "both"] = "none"


class CompareRequest(LabDrawing):
    perturbation: Perturbation = Field(default_factory=Perturbation)


def create_vision_router(get_model, get_checkpoint, class_index, report_directory: Path):
    router = APIRouter(prefix="/api/vision")

    def drawing(payload):
        index = class_index(payload.item_type, payload.item_label)
        if index is None:
            raise HTTPException(status_code=422, detail="Choose a known letter or shape.")
        key = CLASS_NAMES[index]
        points = sample_trajectory(key, payload.canvas_size) if payload.source == "reference" else payload.trajectory
        return index, key.split(":", 1)[1], points

    @router.post("/inspect")
    def inspect(payload: InspectRequest, request: Request):
        with lab_limiter.slot(request):
            graph = architecture()
            if payload.layer not in {layer["name"] for layer in graph["layers"]}:
                raise HTTPException(status_code=422, detail="Unknown CNN layer.")
            index, label, points = drawing(payload)
            image, tensor = cnn_input(points, payload.canvas_size)
            geometry = assess_drawing(payload.item_type, label, points, payload.canvas_size)
            model = get_model()
            return {
                "architecture": graph, "checkpoint": get_checkpoint(), "input": input_payload(image),
                "original": geometry.original_image, "geometric_overlay": geometry.overlay_image,
                "target": CLASS_NAMES[index], "source": payload.source,
                "reason": "The trajectory has no ink." if not points else None,
                "inspection": inspect_tensor(model, image, tensor, payload.layer, index, payload.saliency)
                if model is not None and points else None,
            }

    @router.post("/compare")
    def compare(payload: CompareRequest, request: Request):
        with lab_limiter.slot(request):
            index, label, points = drawing(payload)
            changed, changes = perturb_trajectory(points, payload.canvas_size, payload.perturbation)
            model = get_model()

            def evaluate(trajectory):
                assessment = assess_drawing(payload.item_type, label, trajectory, payload.canvas_size)
                pred = None
                if model is not None and trajectory:
                    _, tensor = cnn_input(trajectory, payload.canvas_size)
                    pred = predict_tensor(model, tensor, index)
                return {
                    "image": assessment.original_image, "overlay": assessment.overlay_image, "quality": assessment.quality,
                    "structure": assessment.components["structural_similarity"],
                    "completeness": assessment.components["stroke_completeness"],
                    "prediction": pred["top_five"][0] if pred else None,
                    "target_confidence": pred["target_confidence"] if pred else None,
                    "points": len(trajectory),
                }

            original = evaluate(points)
            perturbed = original if changed == points else evaluate(changed)
            delta = {key: round(perturbed[key] - original[key], 6)
                     if perturbed[key] is not None and original[key] is not None else None
                     for key in ("quality", "structure", "completeness", "target_confidence")}
            delta["top_confidence"] = (round(perturbed["prediction"]["confidence"] - original["prediction"]["confidence"], 6)
                                       if original["prediction"] and perturbed["prediction"] else None)
            return {"target": CLASS_NAMES[index], "checkpoint": get_checkpoint(), "original": original,
                    "perturbed": perturbed, "delta": delta, "seed": payload.perturbation.seed, "changes": changes}

    @router.get("/evaluation")
    def evaluation():
        return read_evaluation(report_directory, get_checkpoint())

    @router.get("/evaluation/plot/{name}")
    def plot(name: str):
        content = plot_bytes(report_directory, name)
        if content is None:
            raise HTTPException(status_code=404, detail="Plot unavailable.")
        return Response(content, media_type="image/png", headers={"X-Content-Type-Options": "nosniff"})

    return router
