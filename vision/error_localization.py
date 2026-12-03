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
