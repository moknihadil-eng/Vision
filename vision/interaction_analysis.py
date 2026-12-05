"""Observable drawing interaction signals, independent of face and model confidence."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean, median
from typing import Literal

from pydantic import BaseModel, Field

from .preprocessing import strokes
from .scoring import SCORING_VERSION, DrawingAssessment
from .templates import TEMPLATES

VERSION = "interaction-v2"
WEIGHTS = {"corrections_restarts": .25, "repeated_unsuccessful": .20,
           "stroke_errors": .25, "relative_hesitation": .15, "recent_progression": .15}
TECHNICAL = {"limited", "unavailable"}
MIN_OBSERVATIONS = 3
MAX_GAP, PAUSE_SECONDS, MOTION_FRACTION = .35, .75, .003
MIN_TRACKING_LOSS_SECONDS = .32
InputMode = Literal["camera", "pointer", "mouse", "touch", "pen", "mixed"]
CameraState = Literal["permission", "permission_denied", "initializing", "ready", "tracked",
                      "lost", "pointer", "unavailable", "interrupted", "stopped", "completed"]


class TrackingEvent(BaseModel):
    t: float = Field(ge=0, allow_inf_nan=False)
    state: CameraState
    during_stroke: bool = False


class InteractionInput(BaseModel):
    corrections: int | None = Field(default=None, ge=0, le=1000)
    undos: int | None = Field(default=None, ge=0, le=1000)
    restarts: int | None = Field(default=None, ge=0, le=1000)
    tracking_events: list[TrackingEvent] = Field(default_factory=list, max_length=512)
    input_mode: InputMode | None = None
    input_modes: list[InputMode] | None = Field(default=None, max_length=5)
    tracking_events_complete: bool = True


class Recommendation(BaseModel):
    code: str
    message: str
    evidence: dict[str, int | float | str] = Field(default_factory=dict)


class InteractionAnalysis(BaseModel):
    version: str = VERSION
    score: float | None
    category: Literal["unavailable", "low", "moderate", "high"]
    components: dict[str, float | None]
    evidence_coverage: float
    available_signals: list[str]
    unavailable_signals: list[str]
    contributing_factors: list[str]
    metrics: dict[str, float | int | None]
    tracking_status: Literal["observed", "limited", "unavailable", "not_applicable", "unknown"]
    camera_state: CameraState | None = None
    input_mode: InputMode | None = None
    input_modes: list[InputMode] | None = None
    unavailable_reasons: dict[str, str] = Field(default_factory=dict)
    recommendations: list[Recommendation]


@dataclass(frozen=True)
class PracticeObservation:
    item_type: str
    label: str
    scoring_version: str
    quality: float
    success: bool
    recognition: str | None
    errors: tuple[str, ...]
    interaction: InteractionAnalysis | None = None

    @property
    def usable(self):
        return (self.scoring_version == SCORING_VERSION
                and (self.interaction is None or self.interaction.tracking_status not in TECHNICAL)
                and not set(self.errors) & {"empty_drawing", "unsupported_target", "degenerate_drawing"})


def _tracking(telemetry, duration):
    mode = telemetry.input_mode
    camera_used = ("camera" in telemetry.input_modes if telemetry.input_modes is not None
                   else mode in ("camera", "mixed") or mode is None)
    valid = []
    if not telemetry.tracking_events_complete:
        return ("unknown" if camera_used else "not_applicable"), [], None, None, None, False
    for event in telemetry.tracking_events:
        if event.t > duration + .1 or (valid and event.t < valid[-1].t):
            return ("unknown" if camera_used else "not_applicable"), [], None, None, None, False
        if not valid or valid[-1].state != event.state:
            valid.append(event)
    last = next((e.state for e in reversed(valid) if e.state not in ("completed", "pointer")), None)
    if not camera_used:
        return "not_applicable", [], None, None, last, False
    spans = [(e.state, min(duration, e.t), min(duration, valid[i + 1].t) if i + 1 < len(valid) else duration)
             for i, e in enumerate(valid)]
    losses = [span for i, span in enumerate(spans) if i and valid[i - 1].state == "tracked"
              and span[0] == "lost" and span[2] - span[1] >= MIN_TRACKING_LOSS_SECONDS - .002]
    tracked = any(e.state == "tracked" for e in valid)
    device_interruption = any(e.state == "interrupted" for e in valid)
    loss_starts = {start for _, start, _ in losses}
    interrupted_ink = any(e.during_stroke and (min(duration, e.t) in loss_starts
                                               or e.state == "interrupted") for e in valid)
    if not tracked:
        status = "unavailable" if last in ("permission_denied", "unavailable") else "unknown"
        return status, [], None, None, last, interrupted_ink
    loss_seconds = sum(end - start for _, start, end in losses)
    observed = sum(end - start for state, start, end in spans if state == "tracked") + loss_seconds
    status = "limited" if losses or device_interruption else "observed"
    if last == "tracked" and valid[-1].state == "completed":
        last = "completed"
    return status, losses, len(losses), loss_seconds / observed if observed else None, last, interrupted_ink


def _timing(trajectory, canvas, losses, duration):
    active = pause = pauses = observed = links = 0
    width, height = canvas
    threshold = MOTION_FRACTION * max(canvas)
    for path in strokes(trajectory):
        stationary = 0.
        for a, b in zip(path, path[1:]):
            dt = b.t - a.t
            interrupted = any(a.t < end and b.t > start for _, start, end in losses)
            if not 0 <= a.t < b.t <= duration + .1 or dt > MAX_GAP or interrupted:
                if stationary >= PAUSE_SECONDS:
                    pause += stationary
                    pauses += 1
                stationary = 0.
                continue
            observed += dt
            links += 1
            motion = ((width * (b.x - a.x)) ** 2 + (height * (b.y - a.y)) ** 2) ** .5
            if motion < threshold:
                stationary += dt
            else:
                active += dt
                if stationary >= PAUSE_SECONDS:
                    pause += stationary
                    pauses += 1
                stationary = 0.
        if stationary >= PAUSE_SECONDS:
            pause += stationary
            pauses += 1
    return active, pause, pauses, observed, links


def _delta(values):
    return mean(values[-2:]) - mean(values[:2]) if len(values) >= 4 else None


def _bounded(value):
    return round(min(100., max(0., value)), 1)


PRACTICE = {
    "missing_stroke": ("guided_completion", "Follow the reference and fill in the missing stroke."),
    "missing_sections": ("guided_completion", "Follow the reference and fill in the missing sections."),
    "open_outline": ("close_outline", "Try joining the ends to close the shape."),
    "excess_ink": ("short_independent_strokes", "Try short, separate strokes and lift the pen between them."),
    "proportion_mismatch": ("practice_proportions", "Use the reference outline to check the width and height."),
}


def _recommend(errors, history, tracking, losses, success, delta):
    if tracking in TECHNICAL:
        return [Recommendation(code="adjust_camera", message="Keep your hand in view and try a brighter spot, or use touch or a mouse.",
                               evidence={"tracking_status": tracking, **({"losses": losses} if losses is not None else {})})]
    suggestions = []
    used = set()
    for error in errors:
        if error not in PRACTICE:
            continue
        code, message = PRACTICE[error]
        if code in used:
            continue
        used.add(code)
        count = 1 + sum(error in item.errors for item in history)
        suggestions.append(Recommendation(code=code, message=message,
                                          evidence={"error": error, "same_item_observations": count}))
    if len(history) >= 2 and not success and not any(a.success for a in history[-2:]):
        suggestions.append(Recommendation(code="try_guided_exercise", message="Try a simpler exercise or trace the reference first.",
                                          evidence={"consecutive_unsuccessful_attempts": 3}))
    if delta is not None and delta >= 5:
        suggestions.append(Recommendation(code="continue_progress", message="Your recent drawings of this target improved. Try one more, then choose a new target.",
                                          evidence={"quality_change": round(delta, 1)}))
    if not suggestions:
        suggestions.append(Recommendation(code="accurate_completion" if success else "keep_practicing",
                                          message="You completed the target. Keep using a pace that works for you." if success
                                          else "Try another drawing using the reference as a guide.",
                                          evidence={"target_completed": "yes"} if success else {}))
    return suggestions


def analyze_interaction(trajectory, canvas, duration, telemetry: InteractionInput | None,
                        assessment: DrawingAssessment, history, success, weights=None):
    weights = WEIGHTS if weights is None else weights
    if set(weights) != set(WEIGHTS) or any(not 0 <= value <= 1 for value in weights.values()) or abs(sum(weights.values()) - 1) > 1e-6:
        raise ValueError("Interaction weights must be nonnegative and sum to one")
    observed = telemetry or InteractionInput()
    tracking, spans, losses, loss_fraction, camera_state, interrupted_ink = _tracking(observed, duration)
    active, pause, pauses, seconds, links = _timing(trajectory, canvas, spans, duration)
    same = [a for a in history if a.usable and
            (a.item_type, a.label, a.scoring_version) == (assessment.target_type, assessment.target_label, assessment.scoring_version)][-7:]
    errors = [e.code for e in assessment.errors]
    valid = not set(errors) & {"empty_drawing", "unsupported_target", "degenerate_drawing"}
    quality = assessment.components
    complexity = max(1, min((len(v) for v in TEMPLATES.get(f"{assessment.target_type}:{assessment.target_label}", ((),))), default=1))
    complexity = max(complexity, {"SQUARE": 2, "TRIANGLE": 2, "STAR": 4}.get(assessment.target_label, 1))
    correction_count = max(v for v in (observed.corrections, observed.undos, 0) if v is not None)
    actions = correction_count + (observed.restarts or 0)
    has_actions = any(v is not None for v in (observed.corrections, observed.undos, observed.restarts))
    pause_ratio = pause / seconds if observed.input_mode == "camera" and tracking == "observed" and seconds >= 2 else None
    baseline = [a.interaction.metrics["pause_fraction"] for a in same if a.interaction and a.interaction.version == VERSION
                and a.interaction.metrics.get("pause_fraction") is not None]
    behavioral_geometry = valid and (success or not interrupted_ink)
    delta = _delta([a.quality for a in same] + [assessment.quality]) if behavioral_geometry else None
    components = {
        "corrections_restarts": _bounded(100 * actions / (complexity + 1)) if has_actions else None,
        "repeated_unsuccessful": _bounded(100 * (not success) * sum(not a.success for a in same[-3:]) / len(same[-3:]))
        if len(same) >= 2 and behavioral_geometry else None,
        "stroke_errors": _bounded(100 - mean([quality["stroke_completeness"], quality["excess_ink_control"]]))
        if behavioral_geometry else None,
        "relative_hesitation": (_bounded(200 * (pause_ratio - median(baseline) - .10)) if not success else 0.)
        if pause_ratio is not None and len(baseline) >= MIN_OBSERVATIONS else None,
        "recent_progression": _bounded(-4 * delta) if delta is not None else None,
    }
    available = [key for key, value in components.items() if value is not None and weights[key] > 0]
    coverage = sum(weights[key] for key in available)
    score = _bounded(sum(weights[k] * components[k] for k in available) / coverage) if len(available) >= 2 and coverage >= .45 - 1e-9 else None
    geometry_reason = ("Drawing geometry is unavailable." if not valid else
                       "A camera interruption affected active ink in an unfinished drawing.")
    reasons = {
        "corrections_restarts": "Edit counters were not transmitted.",
        "repeated_unsuccessful": "Two comparable prior attempts are required." if behavioral_geometry else geometry_reason,
        "stroke_errors": geometry_reason,
        "relative_hesitation": ("This signal requires reliable webcam tracking and at least two seconds of sampled in-stroke timing."
                                if pause_ratio is None else "Three comparable webcam attempts with measured pause timing are required."),
        "recent_progression": "Three comparable prior attempts are required." if behavioral_geometry else geometry_reason,
    }
    return InteractionAnalysis(
        score=score, category="unavailable" if score is None else "low" if score < 30 else "moderate" if score < 60 else "high",
        components=components, evidence_coverage=round(coverage, 3), available_signals=available,
        unavailable_signals=[k for k in components if k not in available],
        unavailable_reasons={k: reasons[k] for k, value in components.items() if value is None},
        contributing_factors=sorted((k for k in available if components[k] >= 30), key=lambda k: -components[k]),
        metrics={
            "corrections": observed.corrections, "undos": observed.undos, "restarts": observed.restarts,
            "edit_actions_per_stroke": round(actions / complexity, 2) if has_actions else None,
            "prior_same_item_attempts": len(same), "active_drawing_seconds": round(active, 2) if links else None,
            "stroke_count": sum(1 for _ in strokes(trajectory)), "attempt_seconds": round(duration, 3),
            "stationary_seconds": round(pause, 2) if pause_ratio is not None else None,
            "stationary_periods": pauses if pause_ratio is not None else None, "pause_fraction": pause_ratio,
            "stroke_completion_percent": quality["stroke_completeness"] if valid else None,
            "structural_similarity": quality["structural_similarity"] if valid else None,
            "missing_stroke_regions": sum(e == "missing_stroke" for e in errors) if valid else None,
            "excess_ink_percent": round(100 - quality["excess_ink_control"], 1) if valid else None,
            "movement_variability": round(100 - quality["stroke_smoothness"], 1) if valid and links >= 5 else None,
            "tracking_losses": losses, "tracking_loss_fraction": loss_fraction, "quality_change": delta,
            "tracking_loss_seconds": round(sum(end - start for _, start, end in spans), 3) if losses is not None else None,
        }, tracking_status=tracking, camera_state=camera_state, input_mode=observed.input_mode,
        input_modes=observed.input_modes,
        recommendations=_recommend(errors, same if valid else (), tracking, losses, success, delta),
    )


def summarize_practice(observations):
    recent = [a for a in observations if a.usable][-20:]
    groups = defaultdict(list)
    for entry in recent:
        groups[entry.item_type, entry.label].append(entry)
    trends = []
    recurring = []
    recommendations = {}
    for (kind, label), entries in sorted(groups.items()):
        if len(entries) < MIN_OBSERVATIONS:
            continue
        quality_change = _delta([a.quality for a in entries])
        # Restrict score trends further to the same component availability.
        cohorts = defaultdict(list)
        for a in entries:
            if a.interaction and a.interaction.version == VERSION and a.interaction.score is not None:
                cohorts[tuple(a.interaction.available_signals)].append(a.interaction.score)
        difficulty_change = next((d for scores in sorted(cohorts.values(), key=len, reverse=True)
                                  if (d := _delta(scores)) is not None), None)
        trends.append({"item_type": kind, "label": label, "attempts": len(entries),
                       "quality_change": quality_change, "difficulty_change": difficulty_change})
        errors = Counter(code for a in entries for code in set(a.errors) if code in PRACTICE or code == "different_glyph")
        for code, count in sorted(errors.items(), key=lambda pair: (-pair[1], pair[0])):
            if count < 2:
                continue
            recurring.append({"item_type": kind, "label": label, "code": code, "count": count, "attempts": len(entries)})
            rec_code, message = PRACTICE.get(code, ("try_guided_exercise", "Try tracing the reference before drawing it independently."))
            recommendations.setdefault(rec_code, Recommendation(code=rec_code, message=message,
                                       evidence={"target": label, "item_type": kind, "observations": count, "error": code}))
        failed = sum(not a.success for a in entries)
        if failed >= 3:
            recommendations.setdefault("try_guided_exercise", Recommendation(code="try_guided_exercise",
                message="Try a simpler exercise or trace the reference first.", evidence={"target": label, "item_type": kind, "unsuccessful_attempts": failed}))
        if quality_change is not None and quality_change >= 5:
            recommendations.setdefault("continue_progress", Recommendation(code="continue_progress",
                message="Try the next target after one more practice drawing.", evidence={"target": label, "item_type": kind, "quality_change": round(quality_change, 1)}))
    counts = Counter(code for a in recent for code in set(a.errors) if code in PRACTICE or code == "different_glyph")
    edits = [a.interaction.metrics["corrections"] for a in recent if a.interaction and a.interaction.version == VERSION
             and a.interaction.metrics.get("corrections") is not None]
    tracking = [a.interaction.tracking_status for a in observations[-20:] if a.interaction and a.interaction.version == VERSION
                and a.interaction.tracking_status in ("observed", "limited")]
    issues = tracking.count("limited")
    if len(tracking) >= MIN_OBSERVATIONS and issues >= 2:
        recommendations["adjust_camera"] = Recommendation(code="adjust_camera", message="Try a brighter spot and keep your hand in the camera view.",
                                                           evidence={"attempts_with_tracking_issues": issues})
    recognition = [a.recognition for a in recent if a.recognition is not None]
    return {
        "scoring_version": SCORING_VERSION, "analysis_version": VERSION, "comparable_attempts": len(recent),
        "recent_quality": round(mean(a.quality for a in recent), 1) if len(recent) >= MIN_OBSERVATIONS else None,
        "recognition_success_rate": round(100 * recognition.count("correct") / len(recognition), 1) if len(recognition) >= MIN_OBSERVATIONS else None,
        "average_corrections": round(mean(edits), 2) if len(edits) >= MIN_OBSERVATIONS else None,
        "common_errors": [{"code": code, "count": count} for code, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
                          if count >= 2 and len(recent) >= MIN_OBSERVATIONS],
        "recurring_difficulties": recurring, "item_trends": trends,
        "tracking_attempts": len(tracking), "tracking_issue_attempts": issues,
        "recommendations": list(recommendations.values()),
    }
