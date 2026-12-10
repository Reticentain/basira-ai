"""
src/basira/models/export.py
===========================
ONNX export utilities with generic last spatial feature-layer selection.
"""

from __future__ import annotations

import os
import pathlib
from typing import Any, Optional

import torch
import torch.nn as nn

from basira.models.backbone import (
    count_parameters,
    estimate_onnx_size_bytes,
    estimate_onnx_size_mb,
    find_last_feature_layer,
)


class _ModelWithFeatureOutput(nn.Module):
    """Wraps a classifier so forward() returns (logits, last_feature_map)."""

    def __init__(self, model: nn.Module, feature_layer: nn.Module) -> None:
        super().__init__()
        self.model = model
        self._feature_layer = feature_layer
        self._captured: Optional[torch.Tensor] = None
        self._hook = self._feature_layer.register_forward_hook(self._save_feature)

    def _save_feature(self, _mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        self._captured = out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._captured = None
        logits = self.model(x)
        if self._captured is None:
            raise RuntimeError("Feature hook failed to capture last feature layer output.")
        return logits, self._captured

    def remove_hook(self) -> None:
        self._hook.remove()


def export_model_to_onnx(
    model: nn.Module,
    output_path: str | pathlib.Path,
    input_size: tuple[int, int] = (256, 256),
    opset_version: int = 17,
    include_features: bool = False,
) -> dict[str, Any]:
    """
    Export a trained PyTorch model to ONNX atomically while resolving the
    last pre-pooling spatial feature layer generically.
    """
    out_p = pathlib.Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    was_training = model.training
    cpu_model = model.to("cpu", memory_format=torch.contiguous_format)
    cpu_model.eval()

    feat_mod, feat_name, feat_shape = find_last_feature_layer(cpu_model, input_size=input_size)
    n_params = count_parameters(cpu_model)
    est_bytes = estimate_onnx_size_bytes(n_params)
    est_mb = estimate_onnx_size_mb(n_params)

    dummy = torch.randn(1, 3, int(input_size[0]), int(input_size[1]), dtype=torch.float32)
    tmp_path = out_p.parent / f".tmp_{os.getpid()}_{out_p.name}"

    wrapper: Optional[_ModelWithFeatureOutput] = None
    export_mod: nn.Module = cpu_model
    output_names = ["logits"]
    dynamic_axes: dict[str, dict[int, str]] = {
        "input": {0: "batch_size"},
        "logits": {0: "batch_size"},
    }

    if include_features:
        wrapper = _ModelWithFeatureOutput(cpu_model, feat_mod)
        export_mod = wrapper
        output_names = ["logits", "last_features"]
        dynamic_axes["last_features"] = {0: "batch_size"}

    try:
        torch.onnx.export(
            export_mod,
            dummy,
            str(tmp_path),
            export_params=True,
            opset_version=int(opset_version),
            do_constant_folding=True,
            input_names=["input"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )
        os.replace(tmp_path, out_p)
    finally:
        if wrapper is not None:
            wrapper.remove_hook()
        if was_training:
            cpu_model.train()

    actual_bytes = int(out_p.stat().st_size) if out_p.exists() else 0
    return {
        "onnx_path": str(out_p),
        "last_feature_layer": feat_name,
        "feature_shape": list(feat_shape),
        "input_size": [int(input_size[0]), int(input_size[1])],
        "parameter_count": n_params,
        "estimated_onnx_size_bytes": est_bytes,
        "estimated_onnx_size_mb": est_mb,
        "actual_onnx_size_bytes": actual_bytes,
        "actual_onnx_size_mb": float(actual_bytes / (1024.0 * 1024.0)),
    }
