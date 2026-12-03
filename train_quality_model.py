"""Train, evaluate, and explicitly activate the quality CNN."""

import argparse
import hashlib
import io
import json
import math
import os
import random
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from vision.datasets import (
    DATASET_VERSION, EmnistLettersView, SmokeLettersDataset, SyntheticShapesDataset, stratified_indices,
)
from vision.evaluation import classification_metrics, evaluate_checkpoint, predict, write_json
from vision.model import (
    CANDIDATE_CHECKPOINT_NAME, NUM_LETTERS, QUALITY_CHECKPOINT_NAME, QualityCNN,
    build_checkpoint, load_quality_checkpoint,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"
CANDIDATE = MODELS_DIR / CANDIDATE_CHECKPOINT_NAME
ARTIFACTS = Path("artifacts/evaluation")


def reproducible_device(seed, requested, threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    has_cuda = torch.cuda.is_available()
    if requested == "cuda" and not has_cuda:
        raise ValueError("CUDA was requested but PyTorch cannot access a CUDA device")
    return torch.device("cuda" if requested == "cuda" or (requested == "auto" and has_cuda) else "cpu")


def loader_for(dataset, *, batch_size, workers, device, seed, shuffle=False):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        generator=torch.Generator().manual_seed(seed), pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


def open_emnist(data_root, *, train, download):
    from torchvision.datasets import EMNIST

    return EMNIST(root=str(data_root), split="letters", train=train, download=download)


def representative_count(targets, indices=None):
    labels = np.asarray(targets)
    if indices is not None:
        labels = labels[indices]
    counts = np.bincount(labels, minlength=NUM_LETTERS + 1)[1:]
    if len(counts) != NUM_LETTERS or (counts == 0).any():
        raise ValueError("Expected all 26 EMNIST Letters classes")
    return int(np.median(counts))


def training_and_validation(config, data_root, download, *, include_training=True):
    seed = config["seed"]
    if config["protocol"] == "smoke":
        train_count, validation_count = 4, 2
        train = SmokeLettersDataset(train_count, seed, "train")
        validation = SmokeLettersDataset(validation_count, seed, "validation")
    else:
        # Only the official training partition is opened here.
        source = open_emnist(data_root, train=True, download=download)
        train_indices, val_indices = stratified_indices(source.targets, config["validation_fraction"], seed)
        train_count = representative_count(source.targets, train_indices)
        validation_count = representative_count(source.targets, val_indices)
        validation = EmnistLettersView(source, val_indices)
        if include_training:
            from torchvision.transforms import InterpolationMode, RandomAffine

            augment = RandomAffine(
                degrees=8, translate=(.05, .05), scale=(.93, 1.07),
                interpolation=InterpolationMode.BILINEAR, fill=0,
            )
            train = EmnistLettersView(source, train_indices, augment)
    validation = ConcatDataset([validation, SyntheticShapesDataset(validation_count, seed, "validation")])
    if not include_training:
        return validation
    return ConcatDataset([train, SyntheticShapesDataset(train_count, seed, "train")]), validation


def adamw_epoch(model, loader, optimizer, device):
    model.train()
    loss_sum = 0.0
    targets, predictions = [], []
    for images, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(images.to(device))
        loss = nn.functional.cross_entropy(logits, labels.to(device))
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        targets.append(labels)
        predictions.append(logits.detach().argmax(dim=1).cpu())
    summary, _, _ = classification_metrics(torch.cat(targets), torch.cat(predictions))
    return {"loss": loss_sum / summary["samples"], **summary}


def save_atomically(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        write(staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def train(args, checkpoint_path, artifact_dir, *, smoke=False):
    if checkpoint_path.name in (QUALITY_CHECKPOINT_NAME, "quality_cnn.pth") or checkpoint_path.resolve() in (
        (MODELS_DIR / QUALITY_CHECKPOINT_NAME).resolve(), (MODELS_DIR / "quality_cnn.pth").resolve(),
    ):
        raise ValueError("Training must write a candidate checkpoint")
    device = reproducible_device(args.seed, args.device, args.threads)
    config = {
        "protocol": "smoke" if smoke else "full", "seed": args.seed, "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "validation_fraction": args.validation_fraction, "patience": args.patience,
        "lr_patience": args.lr_patience, "workers": args.workers, "threads": args.threads,
        "device": device.type, "torch_version": str(torch.__version__),
        "dataset_version": DATASET_VERSION, "optimizer": "AdamW", "weight_decay": .01,
        "schedule": "ReduceLROnPlateau", "lr_factor": .5, "min_lr": min(1e-6, args.learning_rate),
        "selection_metric": "validation macro F1",
        "class_balance": "one procedural shape-class sample per median letter-class sample",
    }
    train_data, validation_data = training_and_validation(config, args.data_root, args.download)
    config["train_samples"] = len(train_data)
    config["validation_samples"] = len(validation_data)
    loader = partial(loader_for, batch_size=args.batch_size, workers=args.workers, device=device, seed=args.seed)
    train_loader = loader(train_data, shuffle=True)
    validation_loader = loader(validation_data)
    model = QualityCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=config["lr_factor"], patience=args.lr_patience, min_lr=config["min_lr"],
        threshold=0.0,
    )
    history = []
    best = None
    stale_epochs = 0
    artifact_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training {config['protocol']} on {device}: {len(train_data)} train, {len(validation_data)} validation")
    for epoch in range(1, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = adamw_epoch(model, train_loader, optimizer, device)
        logits, labels = predict(model, validation_loader, device)
        validation, _, _ = classification_metrics(labels, logits.argmax(dim=1))
        validation["loss"] = float(nn.functional.cross_entropy(logits, labels))
        if not math.isfinite(train_metrics["loss"]) or not math.isfinite(validation["loss"]):
            raise ValueError("Nonfinite training or validation loss")
        score = validation["macro_f1"]
        scheduler.step(score)
        history.append({"epoch": epoch, "learning_rate": learning_rate, "train": train_metrics,
                        "validation": validation})
        save_atomically(artifact_dir / "training_history.json", lambda path: write_json(path, history))
        print(f"Epoch {epoch}: train loss {train_metrics['loss']:.4f}, validation macro F1 {score:.4f}")
        if best is None or score > best["validation_metrics"]["macro_f1"]:
            best = build_checkpoint(model, config, validation, epoch, history)
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break
    save_atomically(checkpoint_path, lambda path: torch.save(best, path))
    print(f"Saved validation-selected epoch {best['best_epoch']} to {checkpoint_path}")


def evaluate(args, checkpoint_path, directory, *, smoke=False):
    content = checkpoint_path.read_bytes()
    model, checkpoint = load_quality_checkpoint(io.BytesIO(content), allow_smoke=smoke)
    config = checkpoint["training_config"]
    if config.get("dataset_version") != DATASET_VERSION:
        raise ValueError("Checkpoint dataset version cannot be reproduced")
    device = reproducible_device(config["seed"], args.device, args.threads)
    validation = training_and_validation(config, args.data_root, args.download, include_training=False)
    if smoke:
        test_count = 2
        test_letters = SmokeLettersDataset(test_count, config["seed"], "test")
    else:
        # Instantiate the official test partition only for final evaluation.
        official_test = open_emnist(args.data_root, train=False, download=args.download)
        test_count = representative_count(official_test.targets)
        test_letters = EmnistLettersView(official_test)
    test_shapes = SyntheticShapesDataset(test_count, config["seed"], "test")
    test = ConcatDataset([test_letters, test_shapes])
    loader = partial(loader_for, batch_size=args.batch_size, workers=args.workers,
                     device=device, seed=config["seed"])
    evaluate_checkpoint(
        model.to(device), checkpoint, hashlib.sha256(content).hexdigest(), test,
        validation, test_shapes, loader, device, directory, args.robustness_samples,
    )
    print(f"Saved {config['protocol']} evaluation artifacts to {directory}")


def activate(checkpoint_path, report_path):
    content = checkpoint_path.read_bytes()
    load_quality_checkpoint(io.BytesIO(content))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("protocol") != "full" or report.get("checkpoint_sha256") != hashlib.sha256(content).hexdigest():
        raise ValueError("Activation requires a full evaluation report for this exact candidate checkpoint")
    destination = MODELS_DIR / QUALITY_CHECKPOINT_NAME
    save_atomically(destination, lambda path: path.write_bytes(content))
    print(f"Activated {destination}. Restart the API to load it.")


def positive_int(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return integer


def compute_options(parser, *, smoke=False):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu" if smoke else "auto")
    parser.add_argument("--threads", type=positive_int, default=2 if smoke else 4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=positive_int, default=32 if smoke else 128)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="Allow torchvision to fetch EMNIST if missing")


def training_options(parser, *, smoke=False):
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=positive_int, default=1 if smoke else 25)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=.1)
    parser.add_argument("--patience", type=positive_int, default=6)
    parser.add_argument("--lr-patience", type=int, default=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Train and select a candidate using validation only")
    compute_options(fit)
    training_options(fit)
    fit.add_argument("--checkpoint", type=Path, default=CANDIDATE)
    fit.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    test = commands.add_parser("evaluate", help="Run final evaluation on the selected candidate")
    compute_options(test)
    test.add_argument("--checkpoint", type=Path, default=CANDIDATE)
    test.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    test.add_argument("--robustness-samples", type=positive_int, default=200, help="Samples per shape and severity")
    publish = commands.add_parser("activate", help="Publish a fully evaluated candidate after reviewing the report")
    publish.add_argument("--checkpoint", type=Path, default=CANDIDATE)
    publish.add_argument("--report", type=Path, default=ARTIFACTS / "metrics.json")
    smoke = commands.add_parser("smoke", help="Exercise training and evaluation offline on tiny fixtures")
    compute_options(smoke, smoke=True)
    training_options(smoke, smoke=True)
    smoke.add_argument("--artifacts", type=Path, default=Path("artifacts/smoke"))
    smoke.add_argument("--robustness-samples", type=positive_int, default=3)
    args = parser.parse_args(argv)

    try:
        if args.command == "activate":
            activate(args.checkpoint, args.report)
            return
        if args.workers < 0:
            raise ValueError("workers must be nonnegative")
        if args.command in ("train", "smoke"):
            if not 0 <= args.seed < 2**32 or args.lr_patience < 0:
                raise ValueError("seed must be in [0, 2**32) and lr-patience must be nonnegative")
            if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
                raise ValueError("learning-rate must be positive and finite")
            if not 0 < args.validation_fraction < 1:
                raise ValueError("validation-fraction must be between zero and one")
        if args.command == "smoke":
            path = args.artifacts / f"smoke_{QUALITY_CHECKPOINT_NAME}"
            train(args, path, args.artifacts, smoke=True)
            evaluate(args, path, args.artifacts, smoke=True)
        elif args.command == "train":
            train(args, args.checkpoint, args.artifacts)
        else:
            evaluate(args, args.checkpoint, args.artifacts)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
