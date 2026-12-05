import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from vision.model import build_checkpoint
from test_scoring import trajectory


class AttemptApiTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
        )
        cls.addClassCleanup(cls.engine.dispose)
        original_fer = sys.modules.get("fer")
        sys.modules["fer"] = ModuleType("fer")
        try:
            with patch("sqlalchemy.create_engine", return_value=cls.engine):
                import main
        finally:
            if original_fer is None:
                sys.modules.pop("fer", None)
            else:
                sys.modules["fer"] = original_fer
        cls.main = main

    async def request(self, method, path, body=b""):
        messages = []

        async def receive():
            return {"type": "http.request", "body": body}

        async def send(message):
            messages.append(message)

        scope = {
            "type": "http", "method": method, "path": path, "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }
        await self.main.app(scope, receive, send)
        return messages[0]["status"], json.loads(messages[1]["body"])

    async def post(self, path, body):
        return await self.request("POST", path, body)

    async def test_legacy_attempt_and_unavailable_explanation(self):
        payload = {
            "item_type": "LETTER", "item_label": "A", "user_name": "Smoke",
            "started_at": "2026-12-02T10:00:00", "ended_at": "2026-12-02T10:00:01",
            "trajectory": [{"x": .1, "y": .2, "t": 0}, {"x": .5, "y": .2, "t": 1}],
        }
        body = json.dumps(payload).encode()
        with patch.object(self.main, "_quality_model", None):
            status, attempt = await self.post("/api/attempts", body)
            self.assertEqual(status, 200)
            self.assertEqual(attempt["evaluation"]["scoring_version"], "geometry-v1")
            self.assertIsNone(attempt["evaluation"]["predicted_confidence"])
            self.assertIsNone(attempt["experimental_expression"])
            self.assertIsNone(attempt["predicted_mood"])
            self.assertFalse(attempt["success"])
            self.assertEqual((await self.post("/api/explain", body))[0], 503)

    async def test_facial_labels_independent_and_snapshots_never_persisted(self):
        example = {
            "item_type": "LETTER", "item_label": "A", "started_at": "2026-12-02T11:00:00",
            "ended_at": "2026-12-02T11:00:02", "trajectory": [p.model_dump() for p in trajectory("LETTER:A")],
            "interaction_input": {"corrections": 0, "undos": 0, "restarts": 0, "input_mode": "pointer"},
            "face_expression_consent": True, "face_snapshots": ["data:image/png;base64,PRIVATEVALUE"],
        }
        result = []
        with patch.object(self.main, "_quality_model", None):
            for label in ("HAPPY", "ANGRY"):
                with patch.object(self.main, "experimental_expression", return_value=label):
                    payload = {**example, "face_mood": label, "user_name": f"FER {label}"}
                    status, attempt = await self.post("/api/attempts", json.dumps(payload).encode())
                    self.assertEqual(status, 200)
                    self.assertEqual(attempt["experimental_expression"], label)
                    self.assertIsNone(attempt["predicted_mood"])
                    result.append((attempt["score"], attempt["interaction"]))
                    with self.main.SessionLocal() as db:
                        row = db.get(self.main.Attempt, attempt["id"])
                        self.assertNotIn("PRIVATEVALUE", row.extra_json)
                        self.assertNotIn(label, row.extra_json)
        self.assertEqual(result[0], result[1])
        invalid = {**example, "user_name": "Limit", "face_snapshots": example["face_snapshots"] * 4}
        status, error = await self.post("/api/attempts", json.dumps(invalid).encode())
        self.assertEqual(status, 422)
        self.assertNotIn("PRIVATEVALUE", json.dumps(error))
        legacy = {**invalid, "user_name": "Legacy unconsented", "face_expression_consent": False}
        status, response = await self.post("/api/attempts", json.dumps(legacy).encode())
        self.assertEqual(status, 200)
        self.assertIsNone(response["experimental_expression"])

    async def test_nonfinite_request_returns_422(self):
        for x in (b"NaN", b"1e999", b"1.5"):
            body = b'{"item_type":"LETTER","item_label":"A","trajectory":[{"x":' + x + b',"y":0.5,"t":0}]}'
            status, errors = await self.post("/api/explain", body)
            self.assertEqual(status, 422)
            self.assertEqual(errors["detail"][0]["loc"], ["body", "trajectory", 0, "x"])

    async def test_vision_lab_works_without_checkpoint_and_limits_requests(self):
        with patch.object(self.main, "_quality_model", None):
            example = {"item_type": "LETTER", "item_label": "A"}
            status, view = await self.post("/api/vision/inspect", json.dumps(example).encode())
            self.assertEqual(status, 200)
            self.assertIsNone(view["inspection"])
            self.assertNotEqual(view["checkpoint"]["status"], "available")
            self.assertEqual(view["input"]["shape"], [1, 1, 28, 28])
            self.assertTrue(view["geometric_overlay"].startswith("data:image/png"))
            self.assertEqual(await self.post("/api/vision/inspect", b" " * 512001),
                             (413, {"detail": "Vision Lab request exceeds 512 KB."}))
            status, comparison = await self.post("/api/vision/compare",
                json.dumps({**example, "perturbation": {"missing": .55, "seed": 1}}).encode())
            self.assertEqual(status, 200)
            self.assertLess(comparison["delta"]["completeness"], 0)
            self.assertIsNone(comparison["delta"]["top_confidence"])
            self.assertIsNone(comparison["perturbed"]["prediction"])

    async def test_wrong_letter_fails_but_correct_letter_succeeds_without_cnn(self):
        payload = {
            "item_type": "LETTER", "item_label": "A", "user_name": "Geometry",
            "started_at": "2026-12-02T10:00:00", "ended_at": "2026-12-02T10:00:01",
            "interaction_input": {"corrections": 0, "undos": 0, "restarts": 0, "input_mode": "mouse"},
        }
        with patch.object(self.main, "_quality_model", None):
            for letter, success in (("Z", False), ("A", True)):
                payload["trajectory"] = [p.model_dump() for p in trajectory(f"LETTER:{letter}")]
                status, body = await self.post("/api/attempts", json.dumps(payload).encode())
                self.assertEqual(status, 200)
                self.assertEqual(body["success"], success)
                self.assertEqual(body["score"], body["evaluation"]["quality"])
                self.assertIsNone(body["evaluation"]["predicted_label"])
                self.assertEqual(body["interaction"]["evidence_coverage"], .5)
                self.assertEqual(body["interaction"]["tracking_status"], "not_applicable")
            with self.main.SessionLocal() as db:
                history = self.main.get_attempts_history(user_name="Geometry", db=db)
                self.assertEqual(len(history), 2)
                self.assertTrue(all(row.scoring_version == "geometry-v1" for row in history))
                # Simulate a row saved before the scoring version was introduced.
                legacy = db.get(self.main.Attempt, history[-1].id)
                legacy.extra_json = "{}"
                db.commit()
                versions = {row.id: row.scoring_version for row in self.main.get_attempts_history(
                    user_name="Geometry", db=db,
                )}
                self.assertEqual(versions[legacy.id], "legacy")

    async def test_checkpoint_gate_and_explanation_input(self):
        with torch.random.fork_rng():
            torch.manual_seed(0)
            state = self.main.QualityCNN().state_dict()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / self.main.QUALITY_CHECKPOINT_NAME
            with (patch.object(self.main, "QUALITY_MODEL_PATH", path),
                  patch.object(self.main, "_quality_model", None),
                  patch.object(self.main, "_quality_checkpoint"),
                  patch.object(self.main, "_quality_error"),
                  patch.object(self.main, "EVALUATION_DIR", Path(directory))):
                torch.save(state, path)
                self.main._load_quality_model()
                self.assertIsNone(self.main._quality_model)
                status, diagnostics = await self.request("GET", "/api/model/status")
                self.assertEqual(status, 200)
                self.assertFalse(diagnostics["loaded"])
                self.assertFalse(diagnostics["evaluation_artifacts_available"])
                self.assertIn("ValueError", diagnostics["initialization_error"])
                self.assertNotIn(directory, diagnostics["initialization_error"])
                fixture = self.main.QualityCNN()
                fixture.load_state_dict(state)
                torch.save(build_checkpoint(fixture, {"protocol": "full"}, {"macro_f1": 0.0}, 1, []), path)
                self.main._load_quality_model()
                self.assertIsNotNone(self.main._quality_model)
                report = Path(directory) / "metrics.json"
                metrics = {"protocol": "full", "overall": {}, "checkpoint_sha256": "other"}
                report.write_text(json.dumps(metrics), encoding="utf-8")
                _, diagnostics = await self.request("GET", "/api/model/status")
                self.assertFalse(diagnostics["evaluation_artifacts_available"])
                metrics["checkpoint_sha256"] = self.main._quality_checkpoint["sha256"]
                report.write_text(json.dumps(metrics), encoding="utf-8")
                _, diagnostics = await self.request("GET", "/api/model/status")
                self.assertTrue(diagnostics["loaded"])
                self.assertTrue(diagnostics["evaluation_artifacts_available"])
                self.assertEqual(diagnostics["device"], "cpu")
                self.assertEqual(diagnostics["num_classes"], 30)
                self.assertIsNone(diagnostics["initialization_error"])
                payload = {
                    "item_type": "LETTER", "item_label": "A", "canvas_width": 500, "canvas_height": 300,
                    "trajectory": [{"x": .1, "y": .2, "t": 0, "stroke_id": 0}],
                }
                status, explanation = await self.post("/api/explain", json.dumps(payload).encode())
                self.assertEqual(status, 200)
                self.assertTrue(explanation["saliency_image"].startswith("data:image/png;base64,"))
                status, view = await self.post("/api/vision/inspect", json.dumps({
                    **payload, "source": "trajectory", "layer": "features.3", "saliency": "both",
                }).encode())
                self.assertEqual(status, 200)
                self.assertEqual(view["checkpoint"]["status"], "available")
                self.assertEqual(view["checkpoint"]["architecture_version"], 1)
                self.assertEqual(view["inspection"]["activation"]["shape"], [1, 32, 14, 14])
                self.assertEqual(view["inspection"]["top_five"][0]["confidence"], explanation["predicted_confidence"])
                self.assertEqual(set(view["inspection"]["saliency"]), {"predicted", "target"})
