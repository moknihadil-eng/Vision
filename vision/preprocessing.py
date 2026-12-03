"""Quality CNN input contract shared by training and serving."""

import math
from itertools import groupby

import numpy as np
import torch
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

IMG_SIZE = 28
PREPROCESSING_VERSION = 2
QUALITY_CHECKPOINT_NAME = f"quality_cnn_v{PREPROCESSING_VERSION}.pth"
CONTENT_SIZE = 24
SUPERSAMPLE = 8


class TrajectoryPoint(BaseModel):
    x: float = Field(ge=0, le=1, allow_inf_nan=False)
    y: float = Field(ge=0, le=1, allow_inf_nan=False)
    t: float = Field(allow_inf_nan=False)  # seconds relative to attempt start
    stroke_id: int | None = Field(default=None, ge=0)


class CanvasDimensions(BaseModel):
    # Missing axes retain legacy square-normalized geometry.
    canvas_width: float = Field(default=1, gt=0, le=65536)
    canvas_height: float = Field(default=1, gt=0, le=65536)

    @property
    def canvas_size(self):
        return self.canvas_width, self.canvas_height


def strokes(trajectory):
    """Split at every ID transition. Consecutive missing IDs form a legacy stroke."""
    for _, points in groupby(trajectory, key=lambda point: point.stroke_id):
        yield list(points)


def path_length(trajectory, canvas_size=(1, 1)):
    width, height = canvas_size
    longest_side = max(canvas_size)
    return sum(
        math.hypot((b.x - a.x) * (width / longest_side), (b.y - a.y) * (height / longest_side))
        for stroke in strokes(trajectory)
        for a, b in zip(stroke, stroke[1:])
    )


def turning_angles(trajectory, canvas_size=(1, 1)):
    width, height = canvas_size
    for stroke in strokes(trajectory):
        for a, b, c in zip(stroke, stroke[1:], stroke[2:]):
            x1, y1 = (b.x - a.x) * width, (b.y - a.y) * height
            x2, y2 = (c.x - b.x) * width, (c.y - b.y) * height
            mag1, mag2 = math.hypot(x1, y1), math.hypot(x2, y2)
            if mag1 and mag2:
                cosine = (x1 / mag1) * (x2 / mag2) + (y1 / mag1) * (y2 / mag2)
                yield math.acos(max(-1.0, min(1.0, cosine)))


def render_trajectory_to_image(trajectory, canvas_size=(1, 1), *, stroke_width=2.0):
    """Fit physical canvas geometry into a centered antialiased luminance image."""
    size = IMG_SIZE * SUPERSAMPLE
    image = Image.new("L", (size, size))
    width, height = canvas_size
    if not all(math.isfinite(axis) and axis > 0 for axis in canvas_size):
        raise ValueError("Canvas dimensions must be positive and finite")
    if not trajectory:
        return image.resize((IMG_SIZE, IMG_SIZE))

    if any(not (0 <= point.x <= 1 and 0 <= point.y <= 1) for point in trajectory):
        raise ValueError("Trajectory coordinates must be finite and within [0, 1]")
    paths = [[(p.x * width, p.y * height) for p in stroke] for stroke in strokes(trajectory)]
    xs, ys = zip(*(point for path in paths for point in path))
    extent = max(max(xs) - min(xs), max(ys) - min(ys))
    if not math.isfinite(stroke_width) or not 0 < stroke_width < CONTENT_SIZE:
        raise ValueError("Stroke width must be positive and smaller than the content frame")
    radius = max(1, round(SUPERSAMPLE * stroke_width / 2))
    span = CONTENT_SIZE * SUPERSAMPLE - 2 * radius
    left, top = min(xs), min(ys)
    half_width = (max(xs) - left) / extent / 2 if extent else 0
    half_height = (max(ys) - top) / extent / 2 if extent else 0
    center = (size - 1) / 2
    draw = ImageDraw.Draw(image)
    for path in paths:
        pixels = [
            (
                round(center + ((x - left) / extent - half_width) * span),
                round(center + ((y - top) / extent - half_height) * span),
            ) if extent else (round(center), round(center))
            for x, y in path
        ]
        if len(pixels) > 1:
            draw.line(pixels, fill=255, width=2 * radius)
        for x, y in pixels:
            draw.ellipse((x - radius, y - radius, x + radius - 1, y + radius - 1), fill=255)
    return image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)


def center_foreground(image):
    """Fit white-on-black raster training samples inside the same 24px frame."""
    image = image.convert("L")
    centered = Image.new("L", (IMG_SIZE, IMG_SIZE))
    bbox = image.getbbox()
    if bbox:
        cropped = image.crop(bbox)
        scale = CONTENT_SIZE / max(cropped.size)
        width, height = (max(1, round(axis * scale)) for axis in cropped.size)
        cropped = cropped.resize((width, height), Image.Resampling.LANCZOS)
        centered.paste(cropped, ((IMG_SIZE - width) // 2, (IMG_SIZE - height) // 2))
    return centered


def correct_emnist_orientation(image):
    # Raw EMNIST stores rows/columns swapped (TensorFlow Datasets EMNIST catalog).
    return image.transpose(Image.Transpose.TRANSPOSE)


def image_to_tensor(image):
    """Convert a finalized 28x28 grayscale image to float32 [1, 28, 28] in [0, 1]."""
    if image.mode != "L" or image.size != (IMG_SIZE, IMG_SIZE):
        raise ValueError("Expected a 28x28 grayscale image")
    return torch.from_numpy(np.array(image, dtype=np.float32)).unsqueeze(0).div_(255)
