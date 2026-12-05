"""Shape-specific diagnostics on normalized, stroke-aware centerlines."""

import math

import numpy as np


def _outline(paths, join_tolerance):
    paths = [path for path in paths if len(path) > 1]
    if not paths:
        return None
    lengths = [np.linalg.norm(np.diff(path, axis=0), axis=1).sum() for path in paths]
    trace = paths.pop(int(np.argmax(lengths)))
    while paths:
        candidates = [
            (np.linalg.norm(trace[-1] - endpoint), index, reverse)
            for index, path in enumerate(paths) for endpoint, reverse in ((path[0], False), (path[-1], True))
        ]
        gap, index, reverse = min(candidates)
        if gap > join_tolerance:
            break
        next_path = paths.pop(index)
        trace = np.vstack((trace, next_path[::-1] if reverse else next_path))
    return trace


def _simplify(path, tolerance):
    keep = {0, len(path) - 1}
    stack = [(0, len(path) - 1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        interior = path[start + 1:end] - path[start]
        edge = path[end] - path[start]
        length2 = float(edge @ edge)
        if length2:
            projection = np.clip(interior @ edge / length2, 0, 1)
            interior = interior - projection[:, None] * edge
        distance = np.linalg.norm(interior, axis=1)
        index = int(np.argmax(distance))
        if distance[index] > tolerance:
            vertex = start + 1 + index
            keep.add(vertex)
            stack.extend(((start, vertex), (vertex, end)))
    return path[sorted(keep)]


def _corners(trace):
    # Close the outline for corner analysis. The measured closure gap is reported separately.
    far = int(np.argmax(np.linalg.norm(trace - trace[0], axis=1)))
    reduced = np.vstack((_simplify(trace[:far + 1], .045)[:-1],
                         _simplify(np.vstack((trace[far:], trace[0])), .045)[:-1]))
    previous = reduced - np.roll(reduced, 1, axis=0)
    following = np.roll(reduced, -1, axis=0) - reduced
    turns = np.arctan2(
        previous[:, 0] * following[:, 1] - previous[:, 1] * following[:, 0],
        (previous * following).sum(axis=1),
    )
    return reduced[np.abs(turns) > math.radians(35)]


def shape_metrics(label, paths):
    trace = _outline(paths, .075)
    if trace is None or len(trace) < 4:
        return {}, None
    gap = float(np.linalg.norm(trace[0] - trace[-1]))
    closure = max(0.0, 1 - gap / .24)
    metrics = {"closure_gap": gap, "closure": closure}
    if label == "CIRCLE":
        following = np.roll(trace, -1, axis=0)
        perimeter = np.linalg.norm(following - trace, axis=1).sum()
        area = .5 * abs(np.sum(trace[:, 0] * following[:, 1] - trace[:, 1] * following[:, 0]))
        radii = np.linalg.norm(trace - (trace.max(0) + trace.min(0)) / 2, axis=1)
        circularity = float(np.clip(4 * math.pi * area / max(perimeter ** 2, 1e-12), 0, 1))
        radial = float(np.clip(1 - 3 * radii.std() / max(radii.mean(), 1e-8), 0, 1))
        metrics.update(circularity=circularity, radial_consistency=radial)
        return metrics, (circularity + radial + closure) / 3

    vertices = _corners(trace)
    count = len(vertices)
    expected = {"TRIANGLE": 3, "SQUARE": 4, "STAR": 10}[label]
    metrics["corner_count"] = float(count)
    count_quality = max(0., 1 - abs(count - expected) / expected)
    if count != expected:
        return metrics, (count_quality + closure) / 3
    if label == "STAR":
        radii = np.linalg.norm(vertices - vertices.mean(axis=0), axis=1)
        inner, outer = sorted((radii[::2], radii[1::2]), key=np.mean)
        alternation = float(np.clip((outer.min() - inner.max()) / max(outer.mean() * .25, 1e-8), 0, 1))
        metrics["vertex_alternation"] = alternation
        return metrics, (count_quality + alternation + closure) / 3

    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    unit = edges / np.maximum(lengths[:, None], 1e-8)
    angles = np.degrees(np.arccos(np.clip((-unit * np.roll(unit, 1, axis=0)).sum(1), -1, 1)))
    mean_error = float(np.mean(np.abs(angles - (90 if label == "SQUARE" else 60))))
    edge_consistency = float(lengths.min() / max(lengths.max(), 1e-8))
    angle_consistency = max(0., 1 - mean_error / 45)
    metrics.update(mean_angle_error_degrees=mean_error, angle_consistency=angle_consistency,
                   edge_consistency=edge_consistency)
    shape_quality = (angle_consistency + edge_consistency) / 2 if label == "SQUARE" else angle_consistency
    return metrics, (count_quality + shape_quality + closure) / 3
