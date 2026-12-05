import base64
import unittest
from io import BytesIO

import numpy as np
from PIL import Image, ImageColor

from test_scoring import trajectory
from vision.error_localization import COLORS
from vision.preprocessing import TrajectoryPoint
from vision.scoring import assess_drawing


def decode(url):
    return Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1])))


class LocalizationTests(unittest.TestCase):
    def test_missing_excess_and_match_colors_are_from_geometry(self):
        points = trajectory("LETTER:H", omit=(2,))
        points += [TrajectoryPoint(x=.5, y=y, t=1, stroke_id=9) for y in (.1, .9)]
        result = assess_drawing("LETTER", "H", points)
        pixels = np.asarray(decode(result.overlay_image), dtype=np.int16)
        for name, color in COLORS.items():
            # Lanczos filtering can move interior pixels slightly off the palette value.
            difference = np.abs(pixels - ImageColor.getrgb(color)).max(axis=-1)
            self.assertGreater(np.count_nonzero(difference <= 5), 10, name)
        self.assertEqual(decode(result.reference_image).size, (192, 192))

    def test_original_and_overlay_do_not_bridge_strokes(self):
        points = [
            TrajectoryPoint(x=x, y=y, t=i / 30, stroke_id=i // 2)
            for i, (x, y) in enumerate(((.2, .2), (.35, .2), (.65, .8), (.8, .8)))
        ]
        result = assess_drawing("LETTER", "I", points, (500, 300))
        original = decode(result.original_image)
        self.assertEqual(original.size, (240, 144))
        self.assertEqual(original.getpixel((120, 72)), (255, 255, 255))
        # The center of the overlay may show the template, but cannot show drawn ink.
        center = decode(result.overlay_image).getpixel((96, 96))
        self.assertNotIn(center, [ImageColor.getrgb(COLORS[key]) for key in ("matched", "excess")])
