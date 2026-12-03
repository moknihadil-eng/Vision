import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import train_quality_model as training
from vision.datasets import (
    REJECTION_KINDS, SEVERITIES, SPLIT_STREAMS, EmnistLettersView, RejectionDataset,
    SyntheticShapesDataset, generate_shape, sample_rng, stratified_indices,
)
from vision.evaluation import classification_metrics, confidence_calibration
from vision.model import LABEL_TO_INDEX, SHAPE_LABELS, QualityCNN, build_checkpoint, load_quality_checkpoint


class SyntheticDatasetTests(unittest.TestCase):
    def test_reproducible_independent_splits_and_balanced_labels(self):
        samples = 5
        seed = 14
        fingerprints = {}
        for split in ("train", "validation", "test"):
            ds = SyntheticShapesDataset(samples, seed, split)
            repeat = SyntheticShapesDataset(samples, seed, split)
            self.assertEqual(len(ds), samples * 4)
            fingerprints[split] = set()
            for i in reversed(range(len(ds))):
                image, label = ds[i]
                self.assertTrue(torch.equal(image, repeat[i][0]))
                self.assertEqual(label, LABEL_TO_INDEX[f"SHAPE:{SHAPE_LABELS[i // samples]}"])
                self.assertEqual(image.shape, (1, 28, 28))
                self.assertGreater(float(image.max()), .5)
                fingerprints[split].add(image.numpy().tobytes())
            self.assertEqual(len(fingerprints[split]), len(ds))
        self.assertEqual(len(set.union(*fingerprints.values())), 3 * samples * 4)
        stream_keys = [sample_rng(seed, split, 0).integers(2**63) for split in SPLIT_STREAMS]
        self.assertEqual(len(set(stream_keys)), len(SPLIT_STREAMS))

    def test_stress_levels_remain_on_canvas_and_rejection_is_unlabeled(self):
        for shape in SHAPE_LABELS:
            clean, clean_width = generate_shape(shape, 19, "robustness", 5, SEVERITIES["clean"])
            noisy, noisy_width = generate_shape(shape, 19, "robustness", 5, SEVERITIES["high"])
            self.assertEqual(clean_width, noisy_width)
            self.assertNotEqual(clean, noisy)
            for index in range(15):
                points, _ = generate_shape(shape, 19, "robustness", index, SEVERITIES["high"])
                self.assertTrue(all(0 <= p.x <= 1 and 0 <= p.y <= 1 for p in points))
        for kind in REJECTION_KINDS:
            image, label = RejectionDataset(kind, 4, 19)[0]
            self.assertEqual(label, -1)
            self.assertEqual(bool(image.any()), kind != "blank")

    def test_stratification_and_training_opens_only_official_train(self):
        targets = np.repeat(np.arange(1, 27), 10)
        train, val = stratified_indices(targets, .2, 16)
        self.assertEqual((train, val), stratified_indices(targets, .2, 16))
        self.assertFalse(set(train) & set(val))
        self.assertEqual(set(train) | set(val), set(range(len(targets))))
        self.assertTrue(np.all(np.bincount(targets[val])[1:] == 2))

        class Fixture:
            def __len__(self):
                return len(targets)

            def __getitem__(self, index):
                return Image.new("L", (28, 28)), targets[index]

        fixture = Fixture()
        fixture.targets = targets
        self.assertEqual(EmnistLettersView(fixture, [250])[0][1], 25)
        config = {"protocol": "full", "seed": 16, "validation_fraction": .2}
        with patch.object(training, "open_emnist", return_value=fixture) as load:
            training_set, validation_set = training.training_and_validation(config, Path("unused"), False)
            load.assert_called_once_with(Path("unused"), train=True, download=False)
        self.assertEqual(len(training_set), 30 * 8)
        self.assertEqual(len(validation_set), 30 * 2)
        self.assertFalse(set(training_set.datasets[0].indices) & set(validation_set.datasets[0].indices))


class EvaluationTests(unittest.TestCase):
    def test_metrics_count_cross_family_errors_and_calibration(self):
        score, rows, matrix = classification_metrics([0, 0, 26, 26], [0, 26, 26, 0])
        for key in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
            self.assertEqual(score[key], .5)
        self.assertEqual(matrix[0, 26], 1)
        self.assertEqual(rows[26]["support"], 2)
        result = confidence_calibration(torch.zeros(2, 30), torch.tensor([0, 1]))
        self.assertAlmostEqual(result["expected_calibration_error"], .5 - 1 / 30)
        self.assertEqual(sum(row["count"] for row in result["bins"]), 2)


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng():
            torch.manual_seed(42)
            cls.fixture = build_checkpoint(QualityCNN(), {"protocol": "full"}, {"macro_f1": .25}, 1, [])

    def test_checkpoint_metadata_gate(self):
        def load(data, **options):
            buffer = io.BytesIO()
            torch.save(data, buffer)
            buffer.seek(0)
            return load_quality_checkpoint(buffer, **options)

        model, checkpoint = load(self.fixture)
        self.assertIsInstance(model, QualityCNN)
        self.assertFalse(model.training)
        self.assertEqual(checkpoint["class_mapping"], LABEL_TO_INDEX)
        for key, incompatible in (
            ("architecture_version", 9), ("preprocessing_version", 1), ("class_mapping", {}),
            ("training_config", {}), ("validation_metrics", {"macro_f1": float("nan")}),
            ("state_dict", {}),
        ):
            with self.subTest(key=key), self.assertRaises((ValueError, RuntimeError)):
                load({**self.fixture, key: incompatible})
        smoke = {**self.fixture, "training_config": {"protocol": "smoke"}}
        with self.assertRaisesRegex(ValueError, "Smoke checkpoints"):
            load(smoke)
        load(smoke, allow_smoke=True)

    def test_activation_requires_matching_full_report(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            candidate = directory / "candidate.pth"
            report = directory / "metrics.json"
            legacy = directory / "quality_cnn.pth"
            legacy.write_bytes(b"existing weights")
            torch.save(self.fixture, candidate)
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            with patch.object(training, "MODELS_DIR", directory):
                for protocol, checksum in (("smoke", digest), ("full", "stale")):
                    report.write_text(json.dumps({"protocol": protocol, "checkpoint_sha256": checksum}))
                    with self.assertRaisesRegex(ValueError, "exact candidate"):
                        training.activate(candidate, report)
                report.write_text(json.dumps({"protocol": "full", "checkpoint_sha256": digest}))
                training.activate(candidate, report)
            self.assertEqual((directory / training.QUALITY_CHECKPOINT_NAME).read_bytes(), candidate.read_bytes())
            self.assertEqual(legacy.read_bytes(), b"existing weights")
