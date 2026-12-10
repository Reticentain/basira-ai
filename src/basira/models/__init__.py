"""basira.models: generic timm backbones, feature layer discovery, and ONNX export."""

from basira.models.backbone import (
    SUPPORTED_BACKBONES,
    build_timm_model,
    count_parameters,
    estimate_onnx_size_bytes,
    estimate_onnx_size_mb,
    find_last_feature_layer,
    get_spatial_feature_layers,
    resolve_timm_backbone_name,
    sanitize_backbone_for_run_name,
)
from basira.models.export import export_model_to_onnx

__all__ = [
    "SUPPORTED_BACKBONES",
    "build_timm_model",
    "count_parameters",
    "estimate_onnx_size_bytes",
    "estimate_onnx_size_mb",
    "export_model_to_onnx",
    "find_last_feature_layer",
    "get_spatial_feature_layers",
    "resolve_timm_backbone_name",
    "sanitize_backbone_for_run_name",
]
