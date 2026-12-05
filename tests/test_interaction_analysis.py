import base64
import io
import unittest
from unittest.mock import patch

from PIL import Image

from test_scoring import trajectory
from vision import experimental_expression as face
from vision.interaction_analysis import (InteractionInput, PracticeObservation, analyze_interaction, summarize_practice)
from vision.preprocessing import TrajectoryPoint
from vision.scoring import assess_drawing


def events(*items):
    return [dict(t=t, state=state, during_stroke=stroke) for t, state, stroke in items]


def observation(score, *, version="geometry-v1", label="A", errors=(), interaction=None):
    success = score >= 70
    return PracticeObservation("LETTER", label, version, score, success, "correct" if success else "incorrect",
                               errors, interaction)


class InteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = trajectory("LETTER:A")
        cls.drawing = assess_drawing("LETTER", "A", cls.points)
        cls.incomplete = assess_drawing("LETTER", "A", trajectory("LETTER:A", omit=(2,)))

    def analyze(self, data=None, *, assessment=None, points=None, history=(), success=True, duration=8):
        return analyze_interaction(self.points if points is None else points, (1, 1), duration, data,
                                   assessment or self.drawing, history, success)

    def test_unavailable_and_observed_coverage(self):
        unavailable = self.analyze()
        self.assertIsNone(unavailable.score)
        self.assertEqual(unavailable.category, "unavailable")
        self.assertEqual(unavailable.evidence_coverage, .25)
        self.assertIn("corrections_restarts", unavailable.unavailable_signals)
        observed = self.analyze(InteractionInput(corrections=0, undos=0, restarts=0, input_mode="pointer"))
        self.assertEqual(observed.evidence_coverage, .5)
        self.assertEqual(observed.score, 0)
        blank = self.analyze(InteractionInput(corrections=0), assessment=assess_drawing("LETTER", "A", []),
                             points=[], history=[observation(30)] * 3, success=False)
        self.assertIsNone(blank.score)
        self.assertEqual(blank.recommendations[0].code, "keep_practicing")

    def test_corrections_increase_score_without_double_counting_undos(self):
        corrected = self.analyze(InteractionInput(corrections=3, undos=3, restarts=1, input_mode="pointer"))
        undone = self.analyze(InteractionInput(corrections=0, undos=3, restarts=1, input_mode="pointer"))
        self.assertEqual(corrected.score, undone.score)
        self.assertGreater(corrected.score, 0)
        self.assertEqual(corrected.metrics["corrections"], 3)
        self.assertTrue(all(0 <= score <= 100 for score in corrected.components.values() if score is not None))

    def test_tracking_interruptions_are_not_behavioral(self):
        data = InteractionInput(input_mode="camera", tracking_events=events(
            (0, "tracked", False), (2, "lost", True), (2.5, "tracked", False)))
        result = self.analyze(data, assessment=self.incomplete, success=False)
        self.assertEqual(result.tracking_status, "limited")
        self.assertEqual(result.metrics["tracking_losses"], 1)
        self.assertIsNone(result.metrics["stationary_periods"])
        self.assertIsNone(result.score)
        self.assertEqual(result.recommendations[0].code, "adjust_camera")

    def test_short_drop_and_camera_exit_preserve_available_evidence(self):
        for terminal, outcome in (("completed", "completed"), ("stopped", "stopped")):
            with self.subTest(terminal=terminal):
                result = self.analyze(InteractionInput(input_mode="camera", corrections=0, undos=0, restarts=0,
                    tracking_events=events((0, "tracked", False), (1, "lost", True),
                                           (1.033, "tracked", False), (7, terminal, False))))
                self.assertEqual(result.tracking_status, "observed")
                self.assertEqual(result.camera_state, outcome)
                self.assertEqual(result.metrics["tracking_losses"], 0)
                self.assertEqual(result.metrics["tracking_loss_seconds"], 0)
                self.assertEqual(result.evidence_coverage, .5)
                self.assertEqual(result.score, 0)

    def test_confirmed_loss_keeps_reliable_observations(self):
        data = InteractionInput(input_mode="camera", corrections=0, undos=0, restarts=0,
            tracking_events=events((0, "tracked", False), (2, "lost", True),
                                   (2.5, "tracked", False), (8, "completed", False)))
        result = self.analyze(data)
        self.assertEqual(result.tracking_status, "limited")
        self.assertEqual(result.metrics["tracking_loss_seconds"], .5)
        self.assertEqual(result.evidence_coverage, .5)
        self.assertEqual(result.score, 0)
        incomplete = self.analyze(data, assessment=self.incomplete, success=False)
        self.assertEqual(incomplete.available_signals, ["corrections_restarts"])
        self.assertIn("active ink", incomplete.unavailable_reasons["stroke_errors"])

    def test_pointer_fallback_and_incomplete_event_stream(self):
        fallback = self.analyze(InteractionInput(input_mode="touch", input_modes=["touch"], corrections=0,
            tracking_events=events((0, "permission", False), (1, "permission_denied", False),
                                   (2, "pointer", False), (8, "completed", False))))
        self.assertEqual(fallback.tracking_status, "not_applicable")
        self.assertEqual(fallback.camera_state, "permission_denied")
        self.assertIsNone(fallback.metrics["tracking_losses"])
        self.assertEqual(fallback.metrics["stroke_count"], 3)
        incomplete = self.analyze(InteractionInput(input_mode="camera", tracking_events_complete=False, corrections=0))
        self.assertEqual(incomplete.tracking_status, "unknown")
        self.assertEqual(incomplete.evidence_coverage, .5)

    def test_slow_accurate_pauses_are_not_penalized(self):
        points = [TrajectoryPoint(x=.4, y=.3 if i < 22 else .3 + (i - 22) * .005,
                                  t=i * .1, stroke_id=0) for i in range(41)]
        data = InteractionInput(corrections=0, input_mode="camera",
                                tracking_events=events((0, "tracked", False)))
        baseline = self.analyze(data, points=points[22:], duration=12).model_copy(
            update={"metrics": {"pause_fraction": .05}})
        result = self.analyze(data, points=points, duration=12,
                              history=[observation(99, interaction=baseline)] * 3)
        self.assertEqual(result.metrics["stationary_periods"], 1)
        self.assertGreater(result.metrics["pause_fraction"], .4)
        self.assertEqual(result.components["relative_hesitation"], 0.)
        self.assertEqual(result.recommendations[0].code, "accurate_completion")

    def test_pen_up_and_unobserved_intervals_do_not_count_as_pauses(self):
        locations = [(0, 0), (.1, 0), (2.5, 1), (2.6, 1), (5, 1), (5.1, 1)]
        points = [TrajectoryPoint(x=.2 + i * .015, y=.4, t=t, stroke_id=stroke)
                  for i, (t, stroke) in enumerate(locations)]
        result = self.analyze(InteractionInput(input_mode="camera", tracking_events=events((0, "tracked", False))),
                              points=points)
        self.assertAlmostEqual(result.metrics["active_drawing_seconds"], .30)
        self.assertIsNone(result.metrics["pause_fraction"])

    def test_missing_stroke_has_evidence_and_guidance(self):
        result = self.analyze(InteractionInput(corrections=0), assessment=self.incomplete, success=False)
        self.assertEqual(result.recommendations[0].code, "guided_completion")
        self.assertEqual(result.recommendations[0].evidence["error"], "missing_stroke")

    def test_learning_signals_compare_same_item_and_version(self):
        one = summarize_practice([observation(42, errors=("missing_stroke",))])
        self.assertIsNone(one["recent_quality"])
        self.assertFalse(one["recurring_difficulties"])
        history = [observation(25, version="legacy"), observation(20, label="B"),
                   observation(40, errors=("missing_stroke",)), observation(60, errors=("missing_stroke",)),
                   observation(78), observation(92)]
        summary = summarize_practice(history)
        trend = next(item for item in summary["item_trends"] if item["label"] == "A")
        self.assertEqual(trend["quality_change"], 35.)
        self.assertEqual(trend["attempts"], 4)
        self.assertEqual(summary["recurring_difficulties"][0]["count"], 2)
        self.assertTrue(any(r.code == "continue_progress" for r in summary["recommendations"]))
        result = self.analyze(history=history[:-1])
        self.assertGreater(result.metrics["quality_change"], 5)


class FaceConsentTests(unittest.TestCase):
    def test_disabled_or_unconsented_does_not_initialize_fer(self):
        with patch.object(face, "ENABLED", False), patch.object(face, "_detector") as detector:
            self.assertIsNone(face.experimental_expression(True, ["untrusted"]))
            detector.assert_not_called()
        with patch.object(face, "ENABLED", True), patch.object(face, "_detector") as detector:
            self.assertIsNone(face.experimental_expression(False, ["untrusted"]))
            self.assertEqual(face.experimental_expression(True, []), "UNKNOWN")
            detector.assert_not_called()

    def test_failed_face_detection_is_unknown(self):
        img = io.BytesIO()
        Image.new("RGB", (8, 8)).save(img, format="PNG")
        frame = "data:image/png;base64," + base64.b64encode(img.getvalue()).decode()
        with patch.object(face, "ENABLED", True), patch.object(face, "_detector") as detector:
            detector.return_value.detect_emotions.return_value = []
            self.assertEqual(face.experimental_expression(True, [frame]), "UNKNOWN")
