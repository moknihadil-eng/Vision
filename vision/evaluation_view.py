"""Bounded readers for the report files emitted by the existing training CLI."""

import csv
import io
import json
import math

PLOTS = ("confusion_matrix.png", "learning_curves.png", "calibration.png", "dataset_preview.png")
PNG_HEADER = b"\x89PNG\r\n\x1a\n"
PLOT_LIMIT = 8 * 1024 * 1024


def _read(path, limit=512_000):
    try:
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        return data if len(data) <= limit else None
    except OSError:
        return None


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite evaluation number")
    return number


def _json(path):
    data = _read(path)
    if data is not None:
        try:
            return json.loads(data, parse_float=_finite, parse_constant=_finite)
        except (ValueError, UnicodeError):
            pass
    return None


def _class_rows(path):
    data = _read(path, 24_000)
    if not data:
        return []
    try:
        rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
        return [{"class": row["class"], "support": int(row["support"]),
                 **{key: _finite(row[key]) for key in ("precision", "recall", "f1")}}
                for row in rows][:30]
    except (ValueError, UnicodeError, KeyError, TypeError, csv.Error):
        return []


def plot_bytes(directory, name):
    if name not in PLOTS:
        return None
    data = _read(directory / name, PLOT_LIMIT)
    return data if data and data.startswith(PNG_HEADER) else None


def _plot_exists(path):
    try:
        with path.open("rb") as stream:
            return path.stat().st_size <= PLOT_LIMIT and stream.read(len(PNG_HEADER)) == PNG_HEADER
    except OSError:
        return False


def read_evaluation(directory, checkpoint):
    metrics = _json(directory / "metrics.json")
    if not isinstance(metrics, dict) or metrics.get("protocol") not in ("full", "smoke") or not isinstance(metrics.get("overall"), dict):
        return {"status": "unavailable", "reason": "No readable Batch 2 evaluation report. Set KIDS_COACH_EVALUATION_DIR to a finished report directory, or place the report in artifacts/evaluation."}
    digest = metrics.get("checkpoint_sha256")
    active_digest = checkpoint.get("sha256")
    robustness = _json(directory / "robustness_results.json")
    history = _json(directory / "training_history.json")
    return {
        "status": "available", "metrics": metrics, "history": history if isinstance(history, list) else [],
        "per_class": _class_rows(directory / "classification_report.csv"),
        "robustness": robustness if isinstance(robustness, dict) else None,
        "plots": [name for name in PLOTS if _plot_exists(directory / name)],
        "checkpoint_match": (digest == active_digest) if digest and active_digest else None,
        "active_checkpoint": checkpoint,
    }
