"""Deterministic metrics and offline reports for the quality CNN."""

import csv
import json

import numpy as np
import torch
from torch.nn import functional as F

from .datasets import REJECTION_KINDS, SEVERITIES, RejectionDataset, SyntheticShapesDataset
from .model import CLASS_NAMES, NUM_CLASSES, NUM_LETTERS, SHAPE_LABELS


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def classification_metrics(target, predicted):
    matrix = np.bincount(
        np.asarray(target) * NUM_CLASSES + np.asarray(predicted), minlength=NUM_CLASSES ** 2,
    ).reshape(NUM_CLASSES, NUM_CLASSES)
    correct = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)

    def divide(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)

    precision = divide(correct, predicted_support)
    recall = divide(correct, support)
    f1 = divide(2 * correct, support + predicted_support)
    present = support > 0
    summary = {
        "samples": int(support.sum()),
        "accuracy": float(correct.sum() / support.sum()),
        "balanced_accuracy": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
    }
    rows = [
        {"class": name, "precision": float(precision[i]), "recall": float(recall[i]),
         "f1": float(f1[i]), "support": int(support[i])}
        for i, name in enumerate(CLASS_NAMES)
    ]
    return summary, rows, matrix


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    logits, targets = [], []
    for images, labels in loader:
        logits.append(model(images.to(device)).cpu())
        targets.append(labels)
    return torch.cat(logits), torch.cat(targets)


def confidence_calibration(logits, labels, bins=15):
    probabilities = logits.softmax(dim=1)
    confidence, predicted = probabilities.max(dim=1)
    correct = predicted.eq(labels)
    groups = (confidence * bins).long().clamp(max=bins - 1)
    rows = []
    for index in range(bins):
        mask = groups == index
        count = int(mask.sum())
        rows.append({
            "lower": index / bins, "upper": (index + 1) / bins, "count": count,
            "confidence": float(confidence[mask].mean()) if count else None,
            "accuracy": float(correct[mask].float().mean()) if count else None,
        })
    ece = sum(
        row["count"] * abs(row["confidence"] - row["accuracy"])
        for row in rows if row["count"]
    ) / len(labels)
    return {
        "expected_calibration_error": ece,
        "negative_log_likelihood": float(F.cross_entropy(logits, labels)),
        "multiclass_brier": float((probabilities - F.one_hot(labels, NUM_CLASSES)).square().sum(1).mean()),
        "bins": rows,
    }


def robustness_report(model, loader, device, seed, count, threshold):
    levels = []
    for corruption in ("noise", "deformation", "combined"):
        for level, severity in SEVERITIES.items():
            if level == "clean" and corruption != "combined":
                continue
            data = SyntheticShapesDataset(count, seed, "robustness", severity, corruption)
            logits, labels = predict(model, loader(data), device)
            summary, rows, _ = classification_metrics(labels, logits.argmax(dim=1))
            levels.append({
                "corruption": corruption, "level": level, "severity": severity, **summary,
                "per_shape": rows[NUM_LETTERS:],
            })

    rejection = {}
    for kind in REJECTION_KINDS:
        logits, _ = predict(model, loader(RejectionDataset(kind, count * len(SHAPE_LABELS), seed)), device)
        confidence = logits.softmax(dim=1).max(dim=1).values
        accepted = int((confidence >= threshold).sum())
        rejection[kind] = {
            "samples": len(confidence), "accepted_samples": accepted,
            "false_accept_rate": accepted / len(confidence),
            "mean_max_softmax": float(confidence.mean()),
            "p95_max_softmax": float(torch.quantile(confidence, .95)),
        }
    return {
        "source": "synthetic trajectories only",
        "paired_severity_samples": True,
        "noise": "Frame-to-frame jitter and small stroke gaps",
        "deformation": "Shear, stretch and smooth wobble",
        "confidence_threshold": threshold,
        "threshold_source": "5th percentile of in-distribution validation max softmax",
        "severity_levels": levels,
        "rejection_challenges": rejection,
    }


def write_report_plots(directory, matrix, history, calibration, preview, *, smoke):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    label = "Smoke fixtures" if smoke else "EMNIST + synthetic shapes"
    names = [name.split(":")[1] for name in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
    rendered = ax.imshow(matrix, cmap="Blues")
    ax.set(title=f"Test confusion matrix · {label}", xlabel="Predicted", ylabel="True")
    ax.set_xticks(range(NUM_CLASSES), names, rotation=90)
    ax.set_yticks(range(NUM_CLASSES), names)
    fig.colorbar(rendered, ax=ax, label="Sample count")
    fig.savefig(directory / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    fig.suptitle(f"Learning curves · {label}")
    for ax, metric in zip(axes, ("loss", "accuracy", "macro_f1")):
        for split in ("train", "validation"):
            ax.plot([row["epoch"] for row in history], [row[split][metric] for row in history],
                    marker=".", label=split)
        ax.set(xlabel="Epoch", ylabel=metric.replace("_", " "))
        ax.legend()
    fig.savefig(directory / "learning_curves.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    fig.suptitle(f"Test calibration · {label} · ECE {calibration['expected_calibration_error']:.3f}")
    populated = [row for row in calibration["bins"] if row["count"]]
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].scatter([row["confidence"] for row in populated], [row["accuracy"] for row in populated])
    axes[0].set(xlabel="Mean confidence", ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1))
    for row in calibration["bins"]:
        axes[1].bar(row["lower"], row["count"], align="edge", width=row["upper"] - row["lower"])
    axes[1].set(xlabel="Confidence bin", ylabel="Sample count", xlim=(0, 1))
    fig.savefig(directory / "calibration.png", dpi=130)
    plt.close(fig)

    columns = min(8, preview.samples_per_class)
    fig, axes = plt.subplots(len(SHAPE_LABELS), columns, figsize=(max(5.2, columns * 1.4), 5),
                             squeeze=False, layout="constrained")
    fig.suptitle("Held-out synthetic shapes · model inputs")
    for i, name in enumerate(SHAPE_LABELS):
        for j, ax in enumerate(axes[i]):
            image, _ = preview[i * preview.samples_per_class + j]
            ax.imshow(image[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if j == 0:
                ax.set_ylabel(name.title())
    fig.savefig(directory / "dataset_preview.png", dpi=130)
    plt.close(fig)


def evaluate_checkpoint(model, checkpoint, checkpoint_digest, test, validation, preview, loader, device, directory, count):
    directory.mkdir(parents=True, exist_ok=True)
    config = checkpoint["training_config"]
    validation_logits, _ = predict(model, loader(validation), device)
    validation_confidence = validation_logits.softmax(dim=1).max(dim=1).values
    threshold = float(torch.quantile(validation_confidence, .05))
    logits, labels = predict(model, loader(test), device)
    predictions = logits.argmax(dim=1)
    summary, rows, matrix = classification_metrics(labels, predictions)
    letters = labels < NUM_LETTERS
    calibration = confidence_calibration(logits, labels)
    metrics = {
        "protocol": config["protocol"], "checkpoint_sha256": checkpoint_digest,
        "test_source": "offline glyph fixtures + synthetic shapes" if config["protocol"] == "smoke"
        else "official EMNIST Letters test set + held-out synthetic shapes",
        "validation_selection": {"epoch": checkpoint["best_epoch"], **checkpoint["validation_metrics"]},
        "overall": summary,
        "letters": classification_metrics(labels[letters], predictions[letters])[0],
        "shapes": classification_metrics(labels[~letters], predictions[~letters])[0],
        "class_order": list(CLASS_NAMES),
        "confusion_matrix": matrix.tolist(),
        "calibration": calibration,
        "test_coverage_at_validation_threshold": float(
            (logits.softmax(dim=1).max(dim=1).values >= threshold).float().mean()
        ),
    }
    robustness = robustness_report(model, loader, device, config["seed"], count, threshold)
    history = checkpoint["training_history"]
    write_json(directory / "training_history.json", history)
    write_json(directory / "robustness_results.json", robustness)
    with (directory / "classification_report.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report_plots(directory, matrix, history, calibration, preview, smoke=config["protocol"] == "smoke")
    write_json(directory / "metrics.json", metrics)
