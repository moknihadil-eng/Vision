"""Optional, consent-gated FER. Frames and labels are transient."""

import base64
import os
from functools import lru_cache
from io import BytesIO
from threading import Lock

import numpy as np
from PIL import Image

ENABLED = os.environ.get("KIDS_COACH_EXPERIMENTAL_FER") == "1"
MAX_SNAPSHOTS = 3
MAX_ENCODED_LENGTH = 128 * 1024
_lock = Lock()


@lru_cache(maxsize=1)
def _detector():
    try:
        try:
            from fer import FER
        except ImportError:
            from fer.fer import FER
        return FER(mtcnn=False)
    except Exception:
        return None


def experimental_expression(consent, snapshots):
    if not ENABLED or not consent:
        return None
    if not snapshots:
        return "UNKNOWN"
    scores = {}
    with _lock:
        detector = _detector()
        if detector is None:
            return "UNKNOWN"
        for frame in snapshots[:MAX_SNAPSHOTS]:
            try:
                if len(frame) > MAX_ENCODED_LENGTH:
                    continue
                header, encoded = frame.split(",", 1)
                if header not in ("data:image/jpeg;base64", "data:image/png;base64"):
                    continue
                with Image.open(BytesIO(base64.b64decode(encoded, validate=True)), formats=["JPEG", "PNG"]) as image:
                    if image.width > 640 or image.height > 480:
                        continue
                    faces = detector.detect_emotions(np.array(image.convert("RGB")))
                if len(faces) != 1:
                    continue
                for key, value in faces[0].get("emotions", {}).items():
                    if np.isfinite(value):
                        scores[key] = scores.get(key, 0.) + float(value)
            except Exception:
                continue
    return max(scores, key=scores.get).upper() if scores else "UNKNOWN"
