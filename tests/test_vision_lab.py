import base64
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import torch
from fastapi import HTTPException

from vision.evaluation_view import PNG_HEADER, plot_bytes, read_evaluation
from vision.explainability import architecture, cnn_input, input_payload, inspect_tensor, predictions, predict_tensor
from vision.lab_api import LabLimiter
from vision.model import LABEL_TO_INDEX, QualityCNN
from vision.lab_api import sample_trajectory


class CNNInspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng():
            torch.manual_seed(14)
            cls.model = QualityCNN().eval()
        cls.points = sample_trajectory("LETTER:A", (500, 300))
        cls.image, cls.tensor = cnn_input(cls.points, (500, 300))

    def test_input_payload_and_architecture_match_actual_tensors(self):
        graph = architecture()
        self.assertEqual(graph["parameters"], sum(parameter.numel() for parameter in self.model.parameters()))
        self.assertEqual(len(graph["layers"]), 13)
        self.assertEqual(graph["layers"][0]["output_shape"], [1, 32, 28, 28])
        self.assertEqual(graph["layers"][3]["output_shape"], [1, 32, 14, 14])
        self.assertEqual(graph["layers"][7]["output_shape"], [1, 64, 7, 7])
        self.assertEqual(graph["layers"][-1]["output_shape"], [1, 30])
        payload = input_payload(self.image)
        raw = torch.tensor(list(base64.b64decode(payload["pixels_base64"])), dtype=torch.float32)
        torch.testing.assert_close(raw.reshape(1, 1, 28, 28) / payload["pixel_divisor"], self.tensor)

    def test_actual_conv_pool_and_dense_values(self):
        target = LABEL_TO_INDEX["LETTER:A"]
        for name, expected in (("features.0", self.model.features[0](self.tensor)),
                               ("features.3", self.model.features[:4](self.tensor))):
            maps = inspect_tensor(self.model, self.image, self.tensor, name, target)["activation"]
            self.assertEqual(maps["shape"], list(expected.shape))
            self.assertEqual(maps["min"], expected.min().item())
            self.assertEqual(maps["max"], expected.max().item())
            levels = torch.tensor(list(base64.b64decode(maps["values_base64"]))).reshape(expected.shape)
            value_range = maps["max"] - maps["min"]
            reconstructed = maps["min"] + levels / 255 * value_range
            self.assertLessEqual(float((expected.detach() - reconstructed).abs().max()), value_range / 510 + 1e-6)
        dense = inspect_tensor(self.model, self.image, self.tensor, "classifier.1", target)["activation"]
        expected = self.model.classifier[:2](self.model.features(self.tensor)).detach().flatten()
        self.assertAlmostEqual(dense["mean"], expected.mean().item(), places=7)
        self.assertEqual(dense["nonzero"], int(expected.count_nonzero()))
        for unit in dense["strongest"]:
            self.assertAlmostEqual(unit["value"], expected[unit["index"]].item(), places=6)

    def test_predictions_and_input_gradients_are_request_local(self):
        baseline = predict_tensor(self.model, self.tensor, 0)
        top = LABEL_TO_INDEX[baseline["top_five"][0]["label"]]
        target = (top + 1) % 30
        parameter = next(self.model.parameters())
        saved = torch.full_like(parameter, .75)
        parameter.grad = saved.clone()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                one = pool.submit(inspect_tensor, self.model, self.image, self.tensor, "features.7", target, "both")
                two = pool.submit(inspect_tensor, self.model, self.image, self.tensor, "classifier.4", top, "target")
                a, b = one.result(), two.result()
            self.assertEqual(a["top_five"], baseline["top_five"])
            self.assertEqual(a["target_confidence"], predict_tensor(self.model, self.tensor, target)["target_confidence"])
            self.assertEqual(set(a["saliency"]), {"predicted", "target"})
            self.assertNotEqual(a["saliency"]["predicted"]["label"], a["saliency"]["target"]["label"])
            self.assertEqual(set(b["saliency"]), {"target"})
            self.assertEqual(len(b["top_five"]), 5)
            x = self.tensor.detach().clone().requires_grad_(True)
            logits = self.model(x)
            gradient, = torch.autograd.grad(logits[0, target], x)
            self.assertAlmostEqual(a["saliency"]["target"]["max_abs_gradient"], gradient.abs().max().item(), places=7)
            torch.testing.assert_close(parameter.grad, saved)
            self.assertTrue(all(p.grad is None for p in list(self.model.parameters())[1:]))
            self.assertTrue(all(not module._forward_hooks and not module._forward_pre_hooks
                                for module in self.model.modules()))
            self.assertFalse(self.model.training)
            self.assertEqual(predictions(torch.zeros(1, 30), None)["top_five"][0]["label"], "LETTER:A")
        finally:
            parameter.grad = None


class LabBoundaryTests(unittest.TestCase):
    def test_rate_and_concurrency_limits(self):
        limiter = LabLimiter(calls=1, concurrent=1)
        a = SimpleNamespace(client=SimpleNamespace(host="a"))
        b = SimpleNamespace(client=SimpleNamespace(host="b"))
        with limiter.slot(a):
            with self.assertRaises(HTTPException) as raised:
                with limiter.slot(b):
                    pass
            self.assertEqual(raised.exception.status_code, 429)
        with limiter.slot(b):
            pass
        with self.assertRaises(HTTPException):
            with limiter.slot(a):
                pass

    def test_artifacts_absent_partial_and_checkpoint_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(read_evaluation(root, {})["status"], "unavailable")
            (root / "metrics.json").write_text(json.dumps({"protocol": "smoke", "overall": {}, "checkpoint_sha256": "abc"}))
            (root / "classification_report.csv").write_text("class,support,precision,recall,f1\nLETTER:A,2,1,0.5,0.667\n")
            (root / "confusion_matrix.png").write_bytes(PNG_HEADER + b"fixture")
            self.assertIsNone(plot_bytes(root, "../confusion_matrix.png"))
            report = read_evaluation(root, {"sha256": "different"})
            self.assertFalse(report["checkpoint_match"])
            self.assertEqual(report["plots"], ["confusion_matrix.png"])
            self.assertEqual(report["per_class"][0]["support"], 2)
            self.assertIsNone(report["robustness"])
            self.assertTrue(read_evaluation(root, {"sha256": "abc"})["checkpoint_match"])
