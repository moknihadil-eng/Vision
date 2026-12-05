import math
import unittest
from types import SimpleNamespace

from vision.model import CLASS_NAMES
from vision.preprocessing import TrajectoryPoint
from vision.robustness_lab import sample_trajectory
from vision.scoring import COMPONENTS, ScoringConfig, assess_drawing
from vision.templates import TEMPLATES


def trajectory(key, *, variant=0, omit=(), scale=(1., 1.), shift=(0., 0.), canvas=(1., 1.)):
    result = []
    paths = TEMPLATES[key][variant]
    for i, stroke in enumerate(paths):
        if i in omit:
            continue
        for x, y in stroke.points:
            result.append(TrajectoryPoint(x=(x * scale[0] + shift[0]) / canvas[0],
                                          y=(y * scale[1] + shift[1]) / canvas[1],
                                          t=len(result) / 30, stroke_id=i))
    return result


class ScoringTests(unittest.TestCase):
    def test_all_targets_and_legitimate_variants(self):
        self.assertEqual(set(CLASS_NAMES), set(TEMPLATES))
        for key in CLASS_NAMES:
            kind, label = key.split(":")
            for index in range(len(TEMPLATES[key])):
                with self.subTest(key=key, variant=index):
                    result = assess_drawing(kind, label, trajectory(key, variant=index))
                    self.assertEqual(result.status, "correct")
                    self.assertGreater(result.quality, 93)
                    self.assertEqual(set(result.components), set(COMPONENTS))
                    self.assertTrue(all(0 <= score <= 100 for score in result.components.values()))

    def test_shape_measurements_and_distortion(self):
        for name, metric in (("CIRCLE", "circularity"), ("SQUARE", "edge_consistency"),
                             ("TRIANGLE", "angle_consistency"), ("STAR", "vertex_alternation")):
            key = f"SHAPE:{name}"
            good = assess_drawing("SHAPE", name, trajectory(key))
            distorted = assess_drawing("SHAPE", name, trajectory(key, scale=(.42, .94)))
            self.assertGreater(good.quality, distorted.quality + 15)
            self.assertGreater(good.components["proportion_accuracy"], distorted.components["proportion_accuracy"])
            self.assertGreater(good.metrics[metric], .85)
            self.assertLess(good.metrics["closure_gap"], .08)
        circle = trajectory("SHAPE:CIRCLE")
        partial = assess_drawing("SHAPE", "CIRCLE", circle[:-10])
        self.assertGreater(partial.metrics["closure_gap"], .08)
        self.assertIn("open_outline", {error.code for error in partial.errors})

    def test_missing_middle_stroke_feedback(self):
        correct = assess_drawing("LETTER", "A", trajectory("LETTER:A"))
        missing = assess_drawing("LETTER", "A", trajectory("LETTER:A", omit=(2,)))
        self.assertLess(missing.components["stroke_completeness"], correct.components["stroke_completeness"] - 10)
        self.assertIn("horizontal middle stroke", [error.region for error in missing.errors])

    def test_excess_and_retracing_cannot_raise_quality(self):
        input_points = trajectory("LETTER:H")
        correct = assess_drawing("LETTER", "H", input_points)
        retraced = [p.model_copy(update={"stroke_id": p.stroke_id + 10}) for p in input_points]
        again = assess_drawing("LETTER", "H", input_points + retraced)
        self.assertAlmostEqual(correct.quality, again.quality)
        noisy = assess_drawing(
            "LETTER", "H", input_points + [TrajectoryPoint(x=.5, y=y, t=1, stroke_id=3) for y in (.13, .89)],
        )
        self.assertLess(noisy.components["excess_ink_control"], correct.components["excess_ink_control"] - 10)
        self.assertLess(noisy.quality, correct.quality)

    def test_incorrect_with_measured_extra_ink_has_specific_feedback(self):
        points = sample_trajectory("LETTER:A", (500, 300))
        points += [TrajectoryPoint(x=x, y=.24, t=3+i*.05, stroke_id=3) for i, x in enumerate((.2,.8))]
        result = assess_drawing("LETTER", "A", points, (500, 300))
        self.assertEqual(result.status, "incorrect")
        self.assertIn("excess_ink", {error.code for error in result.errors})

    def test_translation_uniform_scale_and_canvas_aspect(self):
        first = assess_drawing("LETTER", "R", trajectory("LETTER:R"))
        second = assess_drawing("LETTER", "R", trajectory(
            "LETTER:R", scale=(.55, .55), shift=(.55, .07), canvas=(5/3, 1),
        ), (500, 300))
        self.assertAlmostEqual(first.quality, second.quality, places=1)
        self.assertAlmostEqual(first.metrics["reference_coverage"], second.metrics["reference_coverage"])

    def test_wrong_letter_related_and_unrelated(self):
        for drawing, target in (("E", "F"), ("F", "E"), ("P", "R"), ("O", "Q"), ("Z", "A")):
            with self.subTest(drawing=drawing, target=target):
                result = assess_drawing("LETTER", target, trajectory(f"LETTER:{drawing}"))
                self.assertNotEqual(result.status, "correct")
                self.assertIsNone(result.predicted_confidence)

    def test_blank_degenerate_invalid_and_config(self):
        blank = assess_drawing("LETTER", "A", [])
        dot = assess_drawing("LETTER", "A", [TrajectoryPoint(x=.5, y=.5, t=0)])
        for drawing in (blank, dot):
            self.assertEqual(drawing.quality, 0)
            self.assertEqual(drawing.status, "uncertain")
            self.assertTrue(drawing.reference_image)
        with self.assertRaises(ValueError):
            assess_drawing("LETTER", "A", [SimpleNamespace(x=math.nan, y=.2)])
        with self.assertRaises(ValueError):
            ScoringConfig(tolerance=0)
        result = assess_drawing("LETTER", "A", trajectory("LETTER:A", omit=(2,)),
                                config=ScoringConfig(weights=(0, 1, 0, 0, 0)))
        self.assertEqual(result.quality, result.components["stroke_completeness"])
