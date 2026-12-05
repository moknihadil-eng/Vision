"""Deterministic perturbations in physical canvas coordinates."""

import math
import random
from itertools import pairwise

from pydantic import BaseModel, ConfigDict, Field

from .preprocessing import TrajectoryPoint, strokes
from .templates import TEMPLATES

MAX_POINTS = 4096


class Perturbation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rotation: float = Field(default=0, ge=-90, le=90)
    translate_x: float = Field(default=0, ge=-.5, le=.5)
    translate_y: float = Field(default=0, ge=-.5, le=.5)
    scale: float = Field(default=1, ge=.5, le=1.5)
    jitter: float = Field(default=0, ge=0, le=.05)
    missing: float = Field(default=0, ge=0, le=.8)
    deformation: float = Field(default=0, ge=-.65, le=.65)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


def sample_trajectory(key, canvas_size):
    width, height = canvas_size
    extent = .8 * min(width, height)
    points = []
    for index, stroke in enumerate(TEMPLATES[key][0]):
        for x, y in stroke.points:
            points.append(TrajectoryPoint(x=.5 + (x - .5) * extent / width,
                                          y=.5 + (y - .5) * extent / height,
                                          t=len(points) / 30, stroke_id=index))
    return points


def _resample(paths, stride, point_budget):
    result = []
    for path in paths:
        out = path[:1]
        for a, b in pairwise(path):
            count = min(point_budget, max(0, math.ceil(math.dist(a[:2], b[:2]) / stride) - 1))
            for i in range(1, count + 1):
                fraction = i / (count + 1)
                out.append(tuple(left + (right - left) * fraction for left, right in zip(a, b)))
            out.append(b)
            point_budget -= count
        result.append(out)
    return result


def perturb_trajectory(points, canvas_size, settings: Perturbation):
    if not points or settings.model_dump(exclude={"seed"}) == Perturbation().model_dump(exclude={"seed"}):
        return list(points), {"clipped_points": 0, "removed_points": 0}
    width, height = canvas_size
    longest = max(canvas_size)
    paths = [[(p.x * width, p.y * height, p.t) for p in group] for group in strokes(points)]
    xs = [p[0] for path in paths for p in path]
    ys = [p[1] for path in paths for p in path]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    a = math.radians(settings.rotation)
    c, s = math.cos(a), math.sin(a)

    def transform(point):
        x, y, t = point
        x, y = x - cx, y - cy
        x, y = x + settings.deformation * y, y * (1 - .35 * settings.deformation)
        return (cx + width * settings.translate_x + settings.scale * (c * x - s * y),
                cy + height * settings.translate_y + settings.scale * (s * x + c * y), t)

    def in_frame(x, y):
        return 0 <= x <= width and 0 <= y <= height

    needs_clip = any(not in_frame(*transform(p)[:2]) for path in paths for p in path)
    if settings.jitter or settings.missing or needs_clip:
        paths = _resample(paths, longest / 128, MAX_POINTS - len(points))
    total_length = sum(math.dist(a[:2], b[:2]) for path in paths for a, b in pairwise(path))
    removed_length = settings.missing * total_length
    start = random.Random(settings.seed).uniform(0, total_length - removed_length)
    jitter = random.Random(settings.seed ^ 0x9E3779B9)
    sigma = longest * settings.jitter
    distance = 0.
    output, next_stroke = [], 0
    removed, clipped = 0, 0
    for path in paths:
        previous = None
        current_stroke = None
        for point in path:
            if previous is not None:
                distance += math.dist(point[:2], previous[:2])
            previous = point
            if removed_length and start <= distance <= start + removed_length:
                removed += 1
                current_stroke = None
                continue
            x, y, t = transform(point)
            if sigma:
                x += jitter.gauss(0, sigma)
                y += jitter.gauss(0, sigma)
            if not in_frame(x, y):
                clipped += 1
                current_stroke = None
                continue
            if current_stroke is None:
                current_stroke = next_stroke
                next_stroke += 1
            output.append(TrajectoryPoint(x=x / width, y=y / height, t=t, stroke_id=current_stroke))
    return output, {"clipped_points": clipped, "removed_points": removed}
