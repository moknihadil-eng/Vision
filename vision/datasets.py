"""EMNIST views and index-seeded synthetic drawing datasets."""

import math
from dataclasses import dataclass
from string import ascii_uppercase

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset

from .model import NUM_LETTERS, SHAPE_LABELS
from .preprocessing import center_foreground, correct_emnist_orientation, image_to_tensor, render_trajectory_to_image

DATASET_VERSION = 1
CANVAS_SIZE = (500, 300)
SPLIT_STREAMS = {"train": 101, "validation": 202, "test": 303, "robustness": 404, "rejection": 505}
SEVERITIES = {"clean": 0.0, "mild": 0.45, "medium": 1.0, "high": 1.8}
REJECTION_KINDS = ("blank", "scribble", "incomplete")


def stratified_indices(targets, validation_fraction, seed):
    """Split within each supplied class, retaining samples on both sides."""
    targets = np.asarray(targets)
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for label in np.unique(targets):
        indices = rng.permutation(np.flatnonzero(targets == label))
        if len(indices) < 2:
            raise ValueError(f"Class {label} needs at least two examples")
        count = max(1, min(len(indices) - 1, round(len(indices) * validation_fraction)))
        validation.extend(indices[:count].tolist())
        train.extend(indices[count:].tolist())
    return rng.permutation(train).tolist(), rng.permutation(validation).tolist()


class EmnistLettersView(Dataset):
    """Torchvision Letters labels 1..26 merge uppercase and lowercase."""

    def __init__(self, source, indices=None, augment=None):
        self.source = source
        self.indices = range(len(source)) if indices is None else indices
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.source[self.indices[index]]
        image = center_foreground(correct_emnist_orientation(image))
        if self.augment is not None:
            image = self.augment(image)
        return image_to_tensor(image), int(label) - 1


def sample_rng(seed, split, index, component=0):
    return np.random.default_rng(np.random.SeedSequence([seed, SPLIT_STREAMS[split], index, component]))


@dataclass(frozen=True)
class DrawPoint:
    x: float
    y: float
    stroke_id: int


def shape_outline(shape, rng, density):
    """Unevenly sample a circle or polygon while retaining polygon vertices."""
    if shape == "CIRCLE":
        count = int(80 * density)
        intervals = rng.uniform(.55, 1.45, count)
        angle = np.r_[0, np.cumsum(intervals) / intervals.sum()] * math.tau
        return np.column_stack((np.cos(angle), np.sin(angle)))

    vertices = {"TRIANGLE": 3, "SQUARE": 4, "STAR": 10}[shape]
    angles = np.arange(vertices) * math.tau / vertices + rng.uniform(-.055, .055, vertices)
    radii = rng.uniform(.93, 1.07, vertices)
    if shape == "STAR":
        radii[1::2] *= rng.uniform(.38, .55)
    corners = np.column_stack((np.cos(angles), np.sin(angles))) * radii[:, None]
    segments = []
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        count = max(4, int(np.linalg.norm(end - start) * density * 12))
        intervals = rng.uniform(.55, 1.45, count)
        weights = np.r_[0, np.cumsum(intervals)[:-1] / intervals.sum()]
        segments.append(start + (end - start) * weights[:, None])
    return np.concatenate([*segments, corners[:1]])


def canvas_points(coordinates, skip=None):
    points = []
    stroke = 0
    for index, (x, y) in enumerate(coordinates):
        if skip is not None and skip[0] <= index < skip[1]:
            if index == skip[0]:
                stroke += 1
            continue
        points.append(DrawPoint(float(x / CANVAS_SIZE[0]), float(y / CANVAS_SIZE[1]), stroke))
    return points


def generate_shape(shape, seed, split, index, severity=None, *, corruption="combined", incomplete=False):
    """Return a physical-canvas trajectory and a width in output-pixel units."""
    rng = sample_rng(seed, split, index)
    noise = sample_rng(seed, split, index, component=1)
    outline = shape_outline(shape, rng, rng.uniform(.65, 1.35))
    trail = np.roll(outline[:-1], rng.integers(len(outline) - 1), axis=0)
    if rng.random() < .5:
        trail = trail[::-1]
    trail = np.concatenate([trail, trail[:1]])

    rotation = rng.uniform(0, math.tau)
    c, s = math.cos(rotation), math.sin(rotation)
    base_aspect = {"train": (.90, 1.10), "validation": (.87, 1.13), "test": (.86, 1.14)}
    stretch = rng.uniform(*base_aspect.get(split, (.86, 1.14)))
    scale = rng.uniform(41, 84)
    translation = [rng.uniform(145, 355), rng.uniform(123, 177)]
    if severity is None:
        ranges = {"train": (.15, .80), "validation": (.25, .85), "test": (.35, .90)}
        severity = noise.uniform(*ranges[split])
    deformation = 0.0 if corruption == "noise" else severity
    jitter = 0.0 if corruption == "deformation" else severity
    phase = noise.uniform(0, math.tau, 2)
    x, y = trail.T
    # Smooth drawing drift, shear and correlated wobble plus small frame-to-frame jitter.
    trail = np.column_stack((
        x + deformation * (.10 * y + .043 * np.sin(4 * y + phase[0])),
        y * (stretch + .035 * deformation) + deformation * .058 * np.sin(3 * x + phase[1]),
    ))
    trail += noise.normal(0, .013 * jitter, trail.shape)
    trail = trail @ np.array([[c, s], [-s, c]])
    canvas_margin = np.minimum(translation, np.subtract(CANVAS_SIZE, translation)) - 1
    scale = min(scale, float(np.min(canvas_margin / np.max(np.abs(trail), axis=0))))
    trail = trail * scale + translation
    width = rng.uniform(1.25, 3.05)
    gap_fraction = noise.uniform(.015, .034) * min(jitter, 1.8)
    gap_start = int(noise.uniform(.12, .78) * len(trail))
    gap_end = gap_start + round(gap_fraction * len(trail))
    if incomplete:
        trail = trail[:max(2, int(noise.uniform(.32, .55) * len(trail)))]
    return canvas_points(trail, (gap_start, gap_end)), width


class SyntheticShapesDataset(Dataset):
    def __init__(self, samples_per_class, seed, split, severity=None, corruption="combined"):
        self.samples_per_class = samples_per_class
        self.seed = seed
        self.split = split
        self.severity = severity
        self.corruption = corruption

    def __len__(self):
        return self.samples_per_class * len(SHAPE_LABELS)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        label = index // self.samples_per_class
        points, width = generate_shape(
            SHAPE_LABELS[label], self.seed, self.split, index, self.severity, corruption=self.corruption,
        )
        image = render_trajectory_to_image(points, CANVAS_SIZE, stroke_width=width)
        return image_to_tensor(image), NUM_LETTERS + label


class RejectionDataset(Dataset):
    """Out-of-distribution synthetic input. The sentinel -1 is never trained."""

    def __init__(self, kind, count, seed):
        if kind not in REJECTION_KINDS:
            raise ValueError(f"Unknown rejection dataset: {kind}")
        self.kind = kind
        self.count = 1 if kind == "blank" else count
        self.seed = seed

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        width = 2.0
        if self.kind == "blank":
            points = []
        elif self.kind == "incomplete":
            shape = SHAPE_LABELS[index % len(SHAPE_LABELS)]
            points, width = generate_shape(shape, self.seed, "rejection", index, 0.8, incomplete=True)
        else:
            rng = sample_rng(self.seed, "rejection", index, component=2)
            # Interpolate between widely scattered waypoints to form a self-crossing scrawl.
            anchors = rng.uniform([125, 66], [375, 234], size=(rng.integers(12, 25), 2))
            points = canvas_points(np.vstack([
                np.linspace(a, b, int(rng.integers(3, 8)), endpoint=False)
                for a, b in zip(anchors, anchors[1:])
            ]))
            width = rng.uniform(1.4, 3.0)
        return image_to_tensor(render_trajectory_to_image(points, CANVAS_SIZE, stroke_width=width)), -1


class SmokeLettersDataset(Dataset):
    """Offline glyph fixtures for exercising plumbing only."""

    def __init__(self, count, seed, split):
        self.count, self.seed, self.split = count, seed, split

    def __len__(self):
        return NUM_LETTERS * self.count

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        label = index // self.count
        rng = sample_rng(self.seed, self.split, index, component=3)
        image = Image.new("L", (48, 48))
        font = ImageFont.load_default(size=int(rng.integers(18, 30)))
        ImageDraw.Draw(image).text((24, 24), ascii_uppercase[label], anchor="mm", font=font, fill=255)
        image = image.rotate(float(rng.uniform(-11, 11)), resample=Image.Resampling.BILINEAR)
        return image_to_tensor(center_foreground(image)), label
