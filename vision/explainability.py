"""Read-only inspection of the production CNN and its actual inputs."""

import base64
from functools import lru_cache
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from .model import ARCHITECTURE_VERSION, CLASS_NAMES, LABEL_TO_INDEX, QualityCNN
from .preprocessing import IMG_SIZE, PREPROCESSING_VERSION, image_to_tensor, render_trajectory_to_image

EXPLANATIONS = {
    "Conv2d": "Learned filters respond to local edge and shape patterns.",
    "BatchNorm2d": "Uses the checkpoint’s running statistics to normalize each channel.",
    "ReLU": "Keeps positive responses and sets negative responses to zero.",
    "MaxPool2d": "Keeps the strongest response in each local window and reduces spatial size.",
    "Flatten": "Rearranges spatial features into a vector without changing their values.",
    "Linear": "Combines input activations. The final linear layer produces class logits.",
    "Dropout": "Passes activations through during evaluation.",
}
MAX_MAP_PIXELS = 32 * 28 * 28


def ordered_layers(model):
    for group, module in (("features", model.features), ("classifier", model.classifier)):
        for name, layer in module.named_children():
            yield f"{group}.{name}", layer


@lru_cache(maxsize=1)
def architecture():
    # A metadata-only pass on meta tensors can run before any checkpoint is available.
    with torch.device("meta"), torch.no_grad():
        model = QualityCNN().eval()
        value = torch.empty(1, 1, IMG_SIZE, IMG_SIZE)
        layers = []
        for name, layer in ordered_layers(model):
            input_shape = list(value.shape)
            value = layer(value)
            kind = type(layer).__name__
            layers.append({
                "name": name, "type": kind, "input_shape": input_shape, "output_shape": list(value.shape),
                "parameters": sum(p.numel() for p in layer.parameters()),
                "explanation": EXPLANATIONS[kind],
            })
        return {"name": "QualityCNN", "version": ARCHITECTURE_VERSION,
                "parameters": sum(p.numel() for p in model.parameters()), "layers": layers}


def cnn_input(trajectory, canvas_size):
    image = render_trajectory_to_image(trajectory, canvas_size)
    return image, image_to_tensor(image).unsqueeze(0)


def png_url(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def input_payload(image):
    return {"image": png_url(image), "shape": [1, 1, image.height, image.width],
            "pixels_base64": base64.b64encode(image.tobytes()).decode("ascii"), "pixel_divisor": 255}


def _device_input(model, tensor):
    if model.training:
        raise ValueError("CNN inspection requires an evaluation-mode checkpoint")
    return tensor.to(next(model.parameters()).device)


def predictions(logits, target_index):
    prob = logits.detach().softmax(dim=1)[0]
    # argmax defines the winning class even in the case of exact logits ties.
    ranked = prob.argsort(descending=True, stable=True)[:5].tolist()
    return {"top_five": [{"label": CLASS_NAMES[i], "confidence": float(prob[i])} for i in ranked],
            "target_confidence": float(prob[target_index]) if target_index is not None else None}


@torch.inference_mode()
def predict_tensor(model, tensor, target_index):
    return predictions(model(_device_input(model, tensor)), target_index)


def _activation(value):
    data = value.detach().to(device="cpu", dtype=torch.float32)
    lo, hi = float(data.min()), float(data.max())
    if data.ndim == 4:
        if data.numel() > MAX_MAP_PIXELS:
            raise ValueError("Activation exceeds the inspection payload limit")
        encoded = ((data - lo) * (255 / (hi - lo))).round().clamp(0, 255) if hi > lo else torch.zeros_like(data)
        return {"kind": "maps", "shape": list(data.shape), "min": lo, "max": hi,
                "values_base64": base64.b64encode(encoded.to(torch.uint8).numpy().tobytes()).decode("ascii")}
    flat = data.flatten()
    strongest = flat.abs().topk(min(12, flat.numel())).indices.tolist()
    return {"kind": "vector", "shape": list(data.shape), "min": lo, "max": hi,
            "mean": float(flat.mean()), "nonzero": int(flat.count_nonzero()),
            "strongest": [{"index": i, "value": float(flat[i])} for i in strongest]}


def _gradient_overlay(image, gradient):
    strength = gradient.detach().abs().cpu()[0, 0].numpy()
    maximum = float(strength.max())
    relative = strength / maximum if maximum else np.zeros_like(strength)
    heat = np.zeros((*strength.shape, 4), dtype=np.uint8)
    heat[:, :, 0] = 255
    heat[:, :, 1] = (105 * (1 - relative)).astype(np.uint8)
    heat[:, :, 3] = np.where(relative > .05, (relative * 235).round(), 0).astype(np.uint8)
    size = (168, 168)
    base = image.resize(size, Image.Resampling.NEAREST).convert("RGBA")
    overlay = Image.fromarray(heat, mode="RGBA").resize(size, Image.Resampling.NEAREST)
    return {"image": png_url(Image.alpha_composite(base, overlay)), "max_abs_gradient": maximum}


def inspect_tensor(model, image, tensor, selected_layer, target_index, saliency="none"):
    """Use explicit request-local traversal and input-only gradients. No hooks or parameter grads."""
    need_grad = saliency != "none"
    with torch.set_grad_enabled(need_grad):
        x = _device_input(model, tensor).detach().requires_grad_(need_grad)
        value = x
        activation = None
        for name, layer in ordered_layers(model):
            value = layer(value)
            if name == selected_layer:
                # Serialize now, before the next in-place ReLU can alter this output.
                activation = _activation(value)
        output = predictions(value, target_index)
        maps = {}
        requested = {}
        if saliency in ("predicted", "both"):
            requested["predicted"] = LABEL_TO_INDEX[output["top_five"][0]["label"]]
        if saliency in ("target", "both") and target_index is not None:
            requested["target"] = target_index
        gradients = {}
        indices = list(dict.fromkeys(requested.values()))
        for step, index in enumerate(indices):
            gradient, = torch.autograd.grad(value[0, index], x, retain_graph=step < len(indices) - 1)
            gradients[index] = _gradient_overlay(image, gradient)
        for role, index in requested.items():
            maps[role] = {"label": CLASS_NAMES[index], **gradients[index]}
    return {"activation": activation, "saliency": maps, **output}


def legacy_saliency(model, trajectory, canvas_size, target_index):
    image, tensor = cnn_input(trajectory, canvas_size)
    result = inspect_tensor(model, image, tensor, None, target_index, "predicted")
    best = result["top_five"][0]
    return (result["saliency"]["predicted"]["image"], best["label"].split(":", 1)[1],
            best["confidence"], result["target_confidence"] or 0.)


def checkpoint_info(status, **metadata):
    return {"status": status, "preprocessing_version": PREPROCESSING_VERSION, **metadata}
