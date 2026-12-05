"""Versioned, model-independent comparison with upright teaching templates."""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from .error_localization import geometric_images, original_image
from .preprocessing import strokes
from .shape_geometry import shape_metrics
from .templates import TEMPLATES

SCORING_VERSION = "geometry-v1"
COMPONENTS = ("structural_similarity", "stroke_completeness", "proportion_accuracy",
              "stroke_smoothness", "excess_ink_control")


@dataclass(frozen=True)
class ScoringConfig:
    # Initial teaching heuristics. Tune against real, annotated attempts before changing versions.
    weights: tuple[float, ...] = (.30, .25, .15, .15, .15)
    tolerance: float = .045
    success_score: float = 70.

    def __post_init__(self):
        if len(self.weights) != len(COMPONENTS) or any(w < 0 for w in self.weights) or not math.isclose(sum(self.weights), 1):
            raise ValueError("The five nonnegative scoring weights must sum to one")
        if not 0 < self.tolerance < .2 or not 0 <= self.success_score <= 100:
            raise ValueError("Invalid geometric evaluation tolerance or success score")


DEFAULT_CONFIG = ScoringConfig()


class Evidence(BaseModel):
    code: str
    message: str
    region: str | None = None
    coverage: float | None = None


class DrawingAssessment(BaseModel):
    scoring_version: str = SCORING_VERSION
    target_type: str
    target_label: str
    status: Literal["correct", "incorrect", "uncertain"]
    predicted_label: str | None = None
    predicted_confidence: float | None = None
    target_confidence: float | None = None
    quality: float
    components: dict[str, float]
    metrics: dict[str, float] = Field(default_factory=dict)
    errors: list[Evidence] = Field(default_factory=list)
    original_image: str
    reference_image: str | None = None
    overlay_image: str | None = None


def _resample(path, step):
    positions = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    keep = np.r_[True, np.diff(positions) > 1e-10]
    if positions[-1] <= 1e-10:
        return path[:1]
    distances = np.linspace(0, positions[-1], max(2, math.ceil(positions[-1] / step) + 1))
    return np.column_stack([np.interp(distances, positions[keep], axis[keep]) for axis in path.T])


def _prepare(paths):
    points = np.concatenate(paths)
    lo, hi = points.min(0), points.max(0)
    width, height = hi - lo
    extent = max(width, height)
    aspect = (width / extent + .035) / (height / extent + .035) if extent else 1.
    normalized = [(.5 + (path - (lo + hi) / 2) * (.80 / extent)) if extent else np.full_like(path, .5)
                  for path in paths]
    length = sum(np.linalg.norm(np.diff(path, axis=0), axis=1).sum() for path in normalized)
    return tuple(_resample(path, max(.015, length / 1400)) for path in normalized), aspect


def _joined_unique(paths):
    points = np.concatenate(paths)
    # Identical retracing should not increase coverage or disproportionately weight ink.
    _, indices = np.unique(np.round(points * 250).astype(int), axis=0, return_index=True)
    return points[np.sort(indices)]


def _nearest(source, target):
    if not len(target):
        return np.full(len(source), np.inf)
    result = []
    for start in range(0, len(source), 192):
        deltas = source[start:start + 192, None, :] - target[None, :, :]
        result.append(np.sqrt(np.einsum("ijk,ijk->ij", deltas, deltas).min(axis=1)))
    return np.concatenate(result) if result else np.empty(0)


def _corner_points(path):
    before, after = np.diff(path, axis=0)[:-1], np.diff(path, axis=0)[1:]
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    angles = np.abs(np.arctan2(cross, (before * after).sum(1)))
    return path[1:-1][angles > math.radians(35)]


@lru_cache(maxsize=None)
def _references(key):
    variants = []
    for variant in TEMPLATES[key]:
        source = [np.asarray(s.points) for s in variant]
        paths, aspect = _prepare(source)
        points = _joined_unique(paths)
        feature_points = np.concatenate([np.vstack((p[0], _corner_points(p), p[-1])) for p in source])
        all_source = np.concatenate(source)
        lo, hi = all_source.min(0), all_source.max(0)
        feature_points = .5 + (feature_points - (lo + hi) / 2) * (.80 / max(hi - lo))
        variants.append((variant, paths, aspect, points, feature_points))
    return variants


def _match(points, aspect, reference, tolerance):
    _, _, ref_aspect, ref_points, _ = reference
    user_distance, ref_distance = _nearest(points, ref_points), _nearest(ref_points, points)
    chamfer = float((user_distance.mean() + ref_distance.mean()) / 2)
    similarity = max(0., 1 - chamfer / (.20 + tolerance))
    coverage = float(np.mean(ref_distance <= tolerance))
    precision = float(np.mean(user_distance <= tolerance))
    proportion = math.exp(-.85 * abs(math.log(aspect / ref_aspect)))
    fit = .40 * similarity + .22 * (coverage + precision) + .16 * proportion
    return fit, similarity, coverage, precision, proportion, chamfer


def _smoothness(paths, expected_corners, tolerance):
    jitter = []
    for path in paths:
        if len(path) < 5:
            continue
        vectors = np.diff(path, axis=0)
        before, after = vectors[:-1], vectors[1:]
        cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
        turns = np.arctan2(cross, (before * after).sum(1))
        deviation = np.abs(np.angle(np.exp(1j * np.diff(turns))))
        usable = _nearest(path[2:-1], expected_corners) > tolerance
        jitter.extend(deviation[usable])
    if not jitter:
        return 1.
    residual = .55 * float(np.mean(jitter)) + .45 * float(np.quantile(jitter, .85))
    return max(0., 1 - residual / 1.05)


def _status(target_fit, alternate_fit, coverage, precision, proportion):
    if alternate_fit >= .82 and alternate_fit - target_fit > .025:
        return "incorrect"
    if target_fit < .55:
        return "incorrect"
    if alternate_fit >= .82 and abs(target_fit - alternate_fit) <= .025:
        return "uncertain"
    if target_fit >= .80 and coverage >= .78 and precision >= .78 and proportion >= .60:
        return "correct"
    return "uncertain"


def assess_drawing(item_type, item_label, trajectory, canvas_size=(1, 1), config=DEFAULT_CONFIG):
    """Compare geometry after translation and uniform scaling, with no rotation or stretching."""
    if not all(math.isfinite(axis) and axis > 0 for axis in canvas_size):
        raise ValueError("Canvas dimensions must be finite and positive")
    if any(not (0 <= point.x <= 1 and 0 <= point.y <= 1) for point in trajectory):
        raise ValueError("Trajectory coordinates must be finite and within [0, 1]")
    target_type, target_label = item_type.strip().upper(), item_label.strip().upper()
    key = f"{target_type}:{target_label}"
    evaluation = DrawingAssessment(
        target_type=target_type, target_label=target_label, status="uncertain", quality=0.,
        components=dict.fromkeys(COMPONENTS, 0.), original_image=original_image(trajectory, canvas_size),
    )
    if key not in TEMPLATES:
        evaluation.errors.append(Evidence(code="unsupported_target", message="No reference is available for this target."))
        return evaluation

    groups = [np.array([(p.x * canvas_size[0], p.y * canvas_size[1]) for p in group]) for group in strokes(trajectory)]
    paths, aspect = _prepare(groups) if groups else ((), 1.)
    extent = max(np.ptp(np.concatenate(groups), axis=0)) if groups else 0.
    drawn_length = sum(np.linalg.norm(np.diff(group, axis=0), axis=1).sum() for group in groups)
    if extent < .012 * max(canvas_size) or drawn_length < .25 * extent:
        reference = _references(key)[0][1]
        evaluation.reference_image, evaluation.overlay_image = geometric_images(
            reference, [np.ones(len(p), dtype=bool) for p in reference], paths,
            [np.ones(len(p), dtype=bool) for p in paths],
        )
        code = "empty_drawing" if not groups else "degenerate_drawing"
        evaluation.errors.append(Evidence(code=code, message="Draw the target using visible strokes across the canvas."))
        return evaluation

    points = _joined_unique(paths)
    tolerance = config.tolerance
    ref, measured = max(
        ((ref, _match(points, aspect, ref, tolerance)) for ref in _references(key)),
        key=lambda pair: pair[1][0],
    )
    fit, structure, coverage, precision, proportion, chamfer = measured
    alternative, alternative_fit = max(
        ((label, _match(points, aspect, other, tolerance)[0]) for label in TEMPLATES
         if label != key and label.startswith(f"{target_type}:") for other in _references(label)),
        key=lambda pair: pair[1], default=("", 0.),
    )
    evaluation.status = _status(fit, alternative_fit, coverage, precision, proportion)
    named_strokes, reference, _, reference_points, expected_corners = ref
    ref_masks = [_nearest(p, points) > tolerance for p in reference]
    extra_masks = [_nearest(p, reference_points) > tolerance for p in paths]
    evaluation.reference_image, evaluation.overlay_image = geometric_images(reference, ref_masks, paths, extra_masks)

    geometry, shape_quality = shape_metrics(target_label, paths) if target_type == "SHAPE" else ({}, None)
    if shape_quality is not None:
        structure = .85 * structure + .15 * shape_quality
    scores = (structure, coverage, proportion, _smoothness(paths, expected_corners, tolerance), precision)
    evaluation.components = {key: round(100 * value, 1) for key, value in zip(COMPONENTS, scores)}
    evaluation.quality = round(100 * sum(weight * value for weight, value in zip(config.weights, scores)), 1)
    evaluation.metrics = {
        "symmetric_chamfer": chamfer, "reference_coverage": coverage, "excess_fraction": 1 - precision,
        "drawing_aspect_ratio": aspect, "reference_aspect_ratio": ref[2], "spatial_tolerance": tolerance,
        "target_fit": fit, "alternative_fit": alternative_fit, **geometry,
    }
    errors = evaluation.errors
    if evaluation.status == "incorrect":
        if alternative_fit >= .82 and alternative_fit - fit > .025:
            errors.append(Evidence(code="different_glyph", message=f"This looks closer to {alternative.split(':')[1]}. Try drawing {target_label}."))
        else:
            if precision < .83:
                errors.append(Evidence(code="excess_ink", message="Reduce the extra lines highlighted in orange."))
            if coverage >= .48 and proportion < .70:
                errors.append(Evidence(code="proportion_mismatch", message="Compare the width and height with the reference."))
            if not errors:
                errors.append(Evidence(code="unrelated_drawing", message="Try following the reference outline first."))
        return evaluation
    if fit >= .60 and coverage >= .48:
        for stroke, mask in zip(named_strokes, ref_masks):
            fraction = 1 - float(mask.mean())
            if fraction < .46 and len(named_strokes) > 1:
                errors.append(Evidence(code="missing_stroke", region=stroke.name, coverage=fraction,
                                       message=f"Complete the {stroke.name}."))
        if geometry.get("closure_gap", 0) > .08 and precision >= .72:
            message = "Close the circle by joining its ends." if target_label == "CIRCLE" else "Join the ends to close the outline."
            errors.append(Evidence(code="open_outline", message=message))
        if coverage < .83 and not any(e.code in ("missing_stroke", "open_outline") for e in errors):
            errors.append(Evidence(code="missing_sections", message="Add the sections highlighted in red."))
        if precision < .83:
            errors.append(Evidence(code="excess_ink", message="Reduce the extra lines highlighted in orange."))
        if proportion < .70:
            errors.append(Evidence(code="proportion_mismatch", message="Compare the width and height with the reference."))
        if scores[3] < .65:
            errors.append(Evidence(code="uneven_strokes", message="Try moving steadily along each stroke."))
    if not errors and evaluation.status == "uncertain":
        errors.append(Evidence(code="uncertain_match", message="Compare your drawing with the reference and try again."))
    return evaluation
