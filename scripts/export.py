"""
scripts/export.py
=================
Export a trained Basira AI checkpoint to ONNX, generically resolving the
backbone architecture and last spatial feature layer across timm models.

Usage:
    python scripts/export.py --run-name efficientnet_b0_referable_seed42
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Optional

import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.data.cache import sync_image_cfg_from_cache_tag
from basira.eval.inference import build_and_load_model
from basira.models.export import export_model_to_onnx


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained Basira AI model to ONNX.")
    parser.add_argument("--run-name", type=str, required=True, help="Run name (used to locate checkpoint)")
    parser.add_argument("--ckpt", type=str, default="best.pt", help="Checkpoint filename or path")
    parser.add_argument("--model", type=str, default=None, help="Optional timm backbone override")
    parser.add_argument("--input-size", type=int, default=None, help="Input spatial size (default: cfg.image.size)")
    parser.add_argument("--output", type=str, default=None, help="Output .onnx path")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument(
        "--include-features",
        action="store_true",
        help="Also export the generically resolved last spatial feature layer output.",
    )
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.set:
        apply_overrides(cfg, args.set)
    sync_image_cfg_from_cache_tag(cfg)

    run_name = args.run_name.strip()
    ckpt_arg = pathlib.Path(args.ckpt)
    if ckpt_arg.exists():
        ckpt_path = ckpt_arg
    else:
        candidates = [
            pathlib.Path(cfg.output.checkpoints) / run_name / args.ckpt,
            _REPO_ROOT / "checkpoints" / run_name / args.ckpt,
        ]
        ckpt_path = next((c for c in candidates if c.exists()), None)
        if ckpt_path is None:
            raise FileNotFoundError(f"Checkpoint '{args.ckpt}' not found for run '{run_name}'.")

    model, ckpt = build_and_load_model(
        ckpt_path, device=torch.device("cpu"), backbone_override=args.model, cfg=cfg
    )
    img_size = int(args.input_size) if args.input_size is not None else int(
        ckpt.get("ablation", {}).get("image_size")
        or ckpt.get("config", {}).get("image", {}).get("size")
        or cfg.image.size
    )

    out_path = (
        pathlib.Path(args.output)
        if args.output
        else pathlib.Path(cfg.output.checkpoints) / run_name / f"{run_name}.onnx"
    )

    meta = export_model_to_onnx(
        model=model,
        output_path=out_path,
        input_size=(img_size, img_size),
        opset_version=args.opset,
        include_features=args.include_features,
    )

    meta_path = out_path.with_suffix(".onnx.json")
    tmp_meta = meta_path.parent / f".tmp_{os.getpid()}_{meta_path.name}"
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_meta, meta_path)

    print(f"Exported ONNX: {meta['onnx_path']}")
    print(f"  Last feature layer : {meta['last_feature_layer']} {tuple(meta['feature_shape'])}")
    print(f"  Parameters         : {meta['parameter_count']:,}")
    print(f"  Est / Actual MB    : {meta['estimated_onnx_size_mb']:.2f} / {meta['actual_onnx_size_mb']:.2f} MB")


if __name__ == "__main__":
    main()
