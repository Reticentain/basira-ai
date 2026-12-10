"""
src/basira/models/backbone.py
=============================
Generic timm backbone construction, parameter/size estimation, and generic
spatial feature layer discovery (for Grad-CAM and ONNX export across CNN and
modern ConvNet architectures such as efficientnet_b0/b2/b3, mobilenetv3_large_100,
and convnext_tiny).
"""

from __future__ import annotations

import re
from typing import Any, Optional

import timm
import torch
import torch.nn as nn

_BACKBONE_ALIASES: dict[str, str] = {
    "mobilenetv3": "mobilenetv3_large_100",
}

SUPPORTED_BACKBONES: tuple[str, ...] = (
    "efficientnet_b0",
    "efficientnet_b2",
    "efficientnet_b3",
    "mobilenetv3_large_100",
    "convnext_tiny",
)


def resolve_timm_backbone_name(backbone: Optional[str]) -> str:
    """Resolve CLI/config backbone name or alias to a canonical timm model name."""
    if not backbone or not str(backbone).strip():
        return "efficientnet_b0"
    raw = str(backbone).strip()
    return _BACKBONE_ALIASES.get(raw.lower(), raw)


def sanitize_backbone_for_run_name(backbone: Optional[str]) -> str:
    """Return a clean filesystem-safe short backbone token for run names."""
    timm_name = resolve_timm_backbone_name(backbone)
    low = timm_name.lower()
    if low == "mobilenetv3_large_100":
        return "mobilenetv3"
    return re.sub(r"[^a-z0-9_.-]+", "_", low)


def build_timm_model(
    backbone: Optional[str] = "efficientnet_b0",
    pretrained: bool = True,
    num_classes: int = 1,
    drop_rate: Optional[float] = None,
) -> nn.Module:
    """Instantiate any timm classification backbone with requested head and weights."""
    timm_name = resolve_timm_backbone_name(backbone)
    kwargs: dict[str, Any] = {
        "pretrained": bool(pretrained),
        "num_classes": int(num_classes),
    }
    if drop_rate is not None:
        kwargs["drop_rate"] = float(drop_rate)
    return timm.create_model(timm_name, **kwargs)


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters in a PyTorch module."""
    return int(sum(p.numel() for p in model.parameters()))


def estimate_onnx_size_bytes(model_or_params: nn.Module | int, bytes_per_param: int = 4) -> int:
    """Estimate serialized ONNX model weight size in bytes (params * bytes_per_param)."""
    n_params = count_parameters(model_or_params) if isinstance(model_or_params, nn.Module) else int(model_or_params)
    return int(n_params * int(bytes_per_param))


def estimate_onnx_size_mb(model_or_params: nn.Module | int, bytes_per_param: int = 4) -> float:
    """Estimate serialized ONNX model size in megabytes (MiB)."""
    return float(estimate_onnx_size_bytes(model_or_params, bytes_per_param=bytes_per_param) / (1024.0 * 1024.0))


def get_spatial_feature_layers(
    model: nn.Module,
    input_size: tuple[int, int] = (256, 256),
    conv_only: bool = True,
) -> list[dict[str, Any]]:
    """
    Run a lightweight forward pass and collect spatial 4D feature layers
    with spatial extent (H > 1, W > 1) BEFORE global average pooling.

    Filtering out 1x1 post-pool layers avoids mistakenly selecting e.g.
    MobileNetV3's `conv_head` (which runs after `global_pool` at 1x1).
    """
    conv_layers: list[dict[str, Any]] = []
    generic_4d_layers: list[dict[str, Any]] = []
    hooks = []

    def make_hook(name: str, mod: nn.Module, is_conv: bool):
        def hook(_m: nn.Module, _inp: Any, out: Any) -> None:
            if isinstance(out, torch.Tensor) and out.ndim == 4:
                h, w = int(out.shape[2]), int(out.shape[3])
                if h > 1 and w > 1:
                    rec = {
                        "name": name,
                        "module": mod,
                        "shape": (h, w),
                        "channels": int(out.shape[1]),
                    }
                    if is_conv:
                        conv_layers.append(rec)
                    generic_4d_layers.append(rec)

        return hook

    for name, mod in model.named_modules():
        if not name:
            continue
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(make_hook(name, mod, True)))
        elif not conv_only and len(list(mod.children())) == 0:
            hooks.append(mod.register_forward_hook(make_hook(name, mod, False)))

    was_training = model.training
    model.eval()
    try:
        first_param = next(model.parameters())
        device = first_param.device
        dtype = first_param.dtype if first_param.is_floating_point() else torch.float32
    except StopIteration:
        device = torch.device("cpu")
        dtype = torch.float32

    dummy = torch.zeros(1, 3, int(input_size[0]), int(input_size[1]), device=device, dtype=dtype)
    with torch.no_grad():
        try:
            _ = model(dummy)
        except Exception:
            pass

    for h in hooks:
        h.remove()
    if was_training:
        model.train()

    return conv_layers if conv_layers else generic_4d_layers


def find_last_feature_layer(
    model: nn.Module,
    input_size: tuple[int, int] = (256, 256),
) -> tuple[nn.Module, str, tuple[int, int]]:
    """
    Generically select the last pre-pooling spatial feature layer (H > 1, W > 1)
    of any timm or custom CNN backbone.
    """
    spatial = get_spatial_feature_layers(model, input_size=input_size, conv_only=False)
    if spatial:
        last = spatial[-1]
        return last["module"], last["name"], last["shape"]

    # Static fallback if forward pass could not capture spatial maps
    last_conv = None
    last_name = "last_conv"
    for n, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
            last_name = n
    if last_conv is None:
        raise ValueError("No spatial feature or nn.Conv2d layer found in model architecture.")
    fallback_shape = (max(1, int(input_size[0]) // 32), max(1, int(input_size[1]) // 32))
    return last_conv, last_name, fallback_shape
