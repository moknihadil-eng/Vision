import base64
import io
import math
import unittest
from types import SimpleNamespace

import torch
from PIL import Image
from pydantic import ValidationError

from vision.preprocessing import (
    CanvasDimensions, TrajectoryPoint, center_foreground, correct_emnist_orientation,
    image_to_tensor, path_length, render_trajectory_to_image, turning_angles,
)


def point(x, y, stroke_id=None):
    return TrajectoryPoint(x=x, y=y, t=0, stroke_id=stroke_id)


class PreprocessingTests(unittest.TestCase):
    def test_stroke_boundaries_and_legacy_points(self):
        points = [point(.1, .1, 0), point(.3, .1, 0), point(.7, .9, 1), point(.9, .9, 1)]
        image = render_trajectory_to_image(points)
        self.assertEqual(image.crop((0, 9, 28, 19)).getbbox(), None)
        self.assertAlmostEqual(path_length(points), .4)
        self.assertEqual(list(turning_angles(points)), [])

        legacy = [point(p.x, p.y) for p in points]
        self.assertIsNotNone(render_trajectory_to_image(legacy).crop((0, 9, 28, 19)).getbbox())
        self.assertGreater(path_length(legacy), .4)
        self.assertEqual(len(list(turning_angles(legacy))), 2)

        reused_id = [point(.1, .1, 0), point(.9, .1, 1), point(.9, .9, 0)]
        self.assertEqual(path_length(reused_id), 0)
        self.assertEqual(render_trajectory_to_image(reused_id).getpixel((14, 14)), 0)

    def test_horizontal_vertical_and_single_point_ink(self):
        for points, expected in [
            ([point(.2, .5), point(.8, .5)], "horizontal"),
            ([point(.5, .2), point(.5, .8)], "vertical"),
            ([point(.8, .1)], "dot"),
        ]:
            with self.subTest(expected=expected):
                ink = render_trajectory_to_image(points).point(lambda value: 255 if value >= 128 else 0)
                left, top, right, bottom = ink.getbbox()
                self.assertLessEqual(abs(left + right - 28), 1)
                self.assertLessEqual(abs(top + bottom - 28), 1)
                if expected == "horizontal":
                    self.assertGreater(right - left, 4 * (bottom - top))
                elif expected == "vertical":
                    self.assertGreater(bottom - top, 4 * (right - left))
                else:
                    self.assertLessEqual(max(right - left, bottom - top), 3)

    def test_circle_preserves_physical_geometry(self):
        points = [
            point(.5 + 80 * math.cos(i * math.tau / 128) / 500,
                  .5 + 80 * math.sin(i * math.tau / 128) / 300)
            for i in range(129)
        ]
        ink = render_trajectory_to_image(points, (500, 300)).point(lambda value: 255 if value >= 128 else 0)
        left, top, right, bottom = ink.getbbox()
        self.assertLessEqual(abs((right - left) - (bottom - top)), 1)
        self.assertEqual(ink.getpixel((14, 14)), 0)

    def test_blank_and_inference_tensor(self):
        self.assertEqual(render_trajectory_to_image([]).getextrema(), (0, 0))
        raster = render_trajectory_to_image([point(.1, .2), point(.9, .8)])
        tensor = image_to_tensor(raster).unsqueeze(0)
        self.assertEqual(tensor.shape, (1, 1, 28, 28))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(tensor.min().item(), 0)
        self.assertGreater(tensor.max().item(), .9)
        self.assertLessEqual(tensor.max().item(), 1)
        self.assertTrue(((tensor > 0) & (tensor < 1)).any())

    def test_coordinate_and_canvas_validation(self):
        for value in (-.1, 1.01, math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    point(value, .5)
                with self.assertRaises(ValidationError):
                    point(.5, value)
                with self.assertRaises(ValueError):
                    render_trajectory_to_image([SimpleNamespace(x=value, y=.5, stroke_id=None)])
        for value in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValidationError):
                CanvasDimensions(canvas_width=value)
        self.assertEqual(CanvasDimensions().canvas_size, (1, 1))

    def test_real_emnist_reference_orientation(self):
        # TFDS EMNIST Letters 3.1.0 visualization, raw rows 3 (K) and 4 (J).
        # https://storage.googleapis.com/tfds-data/visualization/dataframe/emnist-letters-3.1.0.html
        for sample, white, black in [
            (
                "iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAAAAABXZoBIAAABk0lEQVR4nJ2RzysEYRjHv/POTLMmi2URWbFc124j4YKIg2zi4OAgdylnpfUHuIoTB7lQNuugnESSEkopaw8kZSnEmm1mZ551GD/G7uTgOb3v9/N+vz3P8wJ/FOeoCgCI8qEAeHxdbtDePgl2wKSaok43AqEqERkc/EABkLo7BqRKEYwBZKSsdEAs8XW5UTRYa12N55fzw6gBDpD6OsIejyVvnZWMcAtbty8mWYF1RzqRnry81klvESsmhlz2plNq8nX38KJ/phivmYfFLNng3VTrvpbUWKEMFkiYZs5sPAAUzOlZWq9w3tXwPWVJjbhsEvs+tZfCgCtc7QRdvcLT6jV8Cu+Q6n+n48AsZdbK8528IqmxRMzgmzwOxqix6Ud5kh7GC3IQ1xjNJMIMbDlN6uak9xesX1HNiAwgeGqScTfE7MZIiu79ACCNxjVDm/n8SAEA6sbk9PYNAGgbb4rS824zyhFTXWn4al8M7gR+mHcpFZ+WbY/ta1DiV81l+cMBEMC3Pc6fZB0hBxbSEpojs/i/6gMITox83mVpCAAAAABJRU5ErkJggg==",
                [(4, 23), (23, 3)], [(23, 23), (4, 3)],
            ),
            (
                "iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAAAAABXZoBIAAAA5ElEQVR4nOWQvy4EURjFf9+392YohmEz2Uqy0d6sQvSmEbV2q30BndpDeAGNghrxBKLZSBDZYrUSfyKKkShm5hsFiYL7AOKU53eKcw78D8lPK9nw589tJN+/eNhfSyIwP6rf74YzEdodTZu33ViR2dGTjV2MLo/tMQeBxS5Q3bdg9gU7W4cWpjg6w22gPDXs9qyCRkxlYsyBQ3zfCaxA+3pQUl5mkxBy1fWrWiAJRZoWS5l8VmjEVJF2Z68WAIfvrYb5IiVbAFWgetm8+b5P1fe8hgEMglIeX59Uv32rCtSxlX9UH4Y4P0fwL9ztAAAAAElFTkSuQmCC",
                [(15, 4), (10, 20)], [(10, 4), (15, 26)],
            ),
        ]:
            raw = Image.open(io.BytesIO(base64.b64decode(sample)))
            upright = correct_emnist_orientation(raw)
            for xy in white:
                self.assertGreaterEqual(upright.getpixel(xy), 128)
            for xy in black:
                self.assertLess(upright.getpixel(xy), 128)
            self.assertEqual(image_to_tensor(center_foreground(upright)).shape, (1, 28, 28))
