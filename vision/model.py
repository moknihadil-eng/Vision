"""Quality CNN architecture, class order, and checkpoint contract."""

from string import ascii_uppercase

import torch
from torch import nn

from .preprocessing import PREPROCESSING_VERSION, QUALITY_CHECKPOINT_NAME

ARCHITECTURE_VERSION = 1
NUM_LETTERS = len(ascii_uppercase)
SHAPE_LABELS = ("CIRCLE", "SQUARE", "TRIANGLE", "STAR")
CLASS_NAMES = tuple(f"LETTER:{letter}" for letter in ascii_uppercase) + tuple(
    f"SHAPE:{shape}" for shape in SHAPE_LABELS
)
LABEL_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)
CANDIDATE_CHECKPOINT_NAME = f"candidate_{QUALITY_CHECKPOINT_NAME}"


class QualityCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_checkpoint(model, config, validation_metrics, epoch, history):
    return {
        "architecture_version": ARCHITECTURE_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "class_mapping": LABEL_TO_INDEX.copy(),
        "training_config": config,
        "validation_metrics": validation_metrics,
        "best_epoch": epoch,
        "training_history": history,
        "state_dict": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
    }


def load_quality_checkpoint(path, *, allow_smoke=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a versioned quality checkpoint dictionary")
    for key, expected in (
        ("architecture_version", ARCHITECTURE_VERSION),
        ("preprocessing_version", PREPROCESSING_VERSION),
        ("class_mapping", LABEL_TO_INDEX),
    ):
        if checkpoint.get(key) != expected:
            raise ValueError(f"Incompatible quality checkpoint {key}")

    config = checkpoint.get("training_config")
    metrics = checkpoint.get("validation_metrics")
    if not isinstance(config, dict) or config.get("protocol") not in ("full", "smoke"):
        raise ValueError("Missing or invalid checkpoint training configuration")
    if config["protocol"] == "smoke" and not allow_smoke:
        raise ValueError("Smoke checkpoints cannot be used for serving")
    score = metrics.get("macro_f1") if isinstance(metrics, dict) else None
    if not isinstance(score, (int, float)) or not 0 <= score <= 1:
        raise ValueError("Missing or invalid checkpoint validation macro F1")
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError("Missing or invalid quality CNN state_dict")
    model = QualityCNN()
    model.load_state_dict(state, strict=True)
    return model.eval(), checkpoint
