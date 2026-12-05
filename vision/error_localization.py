"""Render geometric evidence independently of the CNN saliency endpoint."""

import base64
from io import BytesIO

from PIL import Image, ImageDraw
from .preprocessing import strokes

COLORS = {"matched": "#15803d", "missing": "#dc2626", "excess": "#c24c0c", "reference": "#9ca3af"}
SIZE = 192
AA = 2


def _png(image, size):
    buffer = BytesIO()
    image.resize(size, Image.Resampling.LANCZOS).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _path(draw, path, size, color, width):
    pixels = [(float(x) * (size[0] - 1), float(y) * (size[1] - 1)) for x, y in path]
    if len(pixels) > 1:
        draw.line(pixels, fill=color, width=width, joint="curve")
    if pixels:
        radius = width / 2
        for x, y in (pixels[0], pixels[-1]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)


def original_image(trajectory, canvas_size):
    """Show the drawing in actual canvas proportions and placement."""
    width, height = canvas_size
    longest = max(width, height)
    output = (max(1, round(240 * width / longest)), max(1, round(240 * height / longest)))
    size = tuple(axis * AA for axis in output)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for path in strokes(trajectory):
        _path(draw, [(p.x, p.y) for p in path], size, "#111827", 3 * AA)
    return _png(image, output)


def _colored_path(draw, path, mask, size, first, second):
    """Color each point's half-segment without connecting separate paths."""
    if len(path) == 1:
        if mask[0] or second:
            _path(draw, path, size, first if mask[0] else second, 3 * AA)
        return
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]
        if mask[i] == mask[i + 1]:
            color = first if mask[i] else second
            if color:
                _path(draw, [a, b], size, color, 3 * AA)
        else:
            middle = (a + b) / 2
            if mask[i]:
                _path(draw, [a, middle], size, first, 3 * AA)
                if second:
                    _path(draw, [middle, b], size, second, 3 * AA)
            else:
                if second:
                    _path(draw, [a, middle], size, second, 3 * AA)
                _path(draw, [middle, b], size, first, 3 * AA)


def geometric_images(reference, missing, user, excess):
    output = (SIZE, SIZE)
    size = (SIZE * AA, SIZE * AA)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for path in reference:
        _path(draw, path, size, "#374151", 3 * AA)
    ref_image = _png(image, output)

    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for path in reference:
        _path(draw, path, size, COLORS["reference"], 7 * AA)
    for path, mask in zip(reference, missing):
        _colored_path(draw, path, mask, size, COLORS["missing"], None)
    for path, mask in zip(user, excess):
        _colored_path(draw, path, mask, size, COLORS["excess"], COLORS["matched"])
    return ref_image, _png(image, output)
