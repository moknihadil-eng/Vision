"""Artifact and dataset helpers for the Colab notebook. Training stays in Batch 2."""

import gzip
import hashlib
import io
import json
import shutil
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

from train_quality_model import open_emnist

LETTERS_MIRROR = "https://huggingface.co/datasets/Heliosoph/EMNIST/resolve/main/"
LETTER_MEMBERS = {
    True: {
        "emnist-letters-train-images-idx3-ubyte.gz": "6288f418a917e007bf5fddb823a2dc7a5c6a35031401b93292a539cb12bd881f",
        "emnist-letters-train-labels-idx1-ubyte.gz": "9759af91ea6bccdf07a6040fd085861f2ec88e37f7c3f5760f6feb57106fbe5c",
    },
    False: {
        "emnist-letters-test-images-idx3-ubyte.gz": "50f0e93d75b99b463e9760b8345866f22587fa2c2fba472730a5ba09c693412d",
        "emnist-letters-test-labels-idx1-ubyte.gz": "924955c31fe7fd809b7303b5c0141282955f4b8390c74cdfd5d80435e0f4b4cb",
    },
}

REPORT_FILES = (
    "metrics.json", "training_history.json", "classification_report.csv", "confusion_matrix.png",
    "learning_curves.png", "calibration.png", "robustness_results.json", "dataset_preview.png",
)


def _read_partition(root, *, train, download):
    source = open_emnist(root, train=train, download=download)
    expected = 124800 if train else 20800
    if len(source) != expected or len(source.data) != expected:
        raise ValueError(f"Unexpected EMNIST Letters partition size. Expected {expected}.")
    print(f"EMNIST Letters {'training' if train else 'test'} partition: {len(source):,} samples")


def prepare_emnist(root, *, train, prefer_mirror=False):
    """Prepare one partition and return whether the checked mirror was needed."""
    root = Path(root)
    try:
        _read_partition(root, train=train, download=False)
        return False
    except (RuntimeError, OSError, ValueError):
        pass
    if not prefer_mirror:
        timeout = socket.getdefaulttimeout()
        try:
            socket.setdefaulttimeout(45)
            _read_partition(root, train=train, download=True)
            return False
        except (RuntimeError, OSError, ValueError) as exc:
            print(f"Official archive unavailable ({exc}). Trying the checksum-pinned Letters mirror.")
        finally:
            socket.setdefaulttimeout(timeout)

    raw = root / "EMNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=raw) as folder:
        staging = Path(folder)
        for filename, expected in LETTER_MEMBERS[train].items():
            archive = staging / filename
            with urlopen(LETTERS_MIRROR + filename + "?download=true", timeout=90) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
            with archive.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected:
                raise ValueError(f"EMNIST mirror checksum mismatch for {filename}")
            path = staging / filename.removesuffix(".gz")
            with gzip.open(archive, "rb") as compressed, path.open("wb") as output:
                shutil.copyfileobj(compressed, output)
        for filename in LETTER_MEMBERS[train]:
            name = filename.removesuffix(".gz")
            (staging / name).replace(raw / name)
    _read_partition(root, train=train, download=False)
    return True


def export_results(checkpoint_path, report_dir, output_path):
    import torch
    from vision.model import ARCHITECTURE_VERSION, CLASS_NAMES, LABEL_TO_INDEX, NUM_CLASSES, load_quality_checkpoint
    from vision.preprocessing import CONTENT_SIZE, IMG_SIZE, PREPROCESSING_VERSION, SUPERSAMPLE

    checkpoint_path, report_dir, output_path = map(Path, (checkpoint_path, report_dir, output_path))
    content = checkpoint_path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    model, checkpoint = load_quality_checkpoint(io.BytesIO(content))
    if checkpoint["training_config"]["device"] != "cuda":
        raise ValueError("Expected a candidate trained with CUDA")
    with torch.inference_mode():
        logits = model(torch.zeros((1, 1, IMG_SIZE, IMG_SIZE), dtype=torch.float32))
    if logits.shape != (1, NUM_CLASSES) or not torch.isfinite(logits).all():
        raise ValueError("Checkpoint failed the CPU inference compatibility check")
    report = json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))
    if (report.get("protocol") != "full" or report.get("checkpoint_sha256") != digest
            or report.get("class_order") != list(CLASS_NAMES)):
        raise ValueError("Full evaluation report does not match the candidate checkpoint and classes")
    missing = [name for name in REPORT_FILES if not (report_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing evaluation artifacts: {', '.join(missing)}")
    metadata = {
        "architecture_version": ARCHITECTURE_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "checkpoint_sha256": digest,
        "input": {"shape_chw": [1, IMG_SIZE, IMG_SIZE], "dtype": "float32", "range": [0, 1],
                  "foreground": "white", "background": "black", "content_size": CONTENT_SIZE,
                  "supersampling": SUPERSAMPLE, "emnist_orientation": "transpose",
                  "trajectory": "aspect-preserving centered strokes using canvas dimensions"},
    }
    with TemporaryDirectory(dir=output_path.parent) as folder:
        staged = Path(folder) / output_path.name
        with ZipFile(staged, "w", ZIP_DEFLATED) as result:
            result.writestr(f"models/{checkpoint_path.name}", content)
            result.writestr("models/quality_label_to_index.json", json.dumps(LABEL_TO_INDEX, indent=2))
            result.writestr("models/preprocessing_metadata.json", json.dumps(metadata, indent=2))
            result.writestr("models/training_config.json", json.dumps(checkpoint["training_config"], indent=2))
            for name in REPORT_FILES:
                result.write(report_dir / name, f"artifacts/evaluation/{name}")
        staged.replace(output_path)
    return output_path
