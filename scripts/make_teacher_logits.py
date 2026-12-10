"""
scripts/make_teacher_logits.py
==============================
Offline Knowledge Distillation: generate per-image teacher logits on training splits.

Runs a trained teacher checkpoint on `eyepacs_train` (and `aptos_train` when
two-source training is used) at the teacher's preprocessing resolution using
strictly un-augmented images (`train=False`), then atomically writes per-image
logits keyed by `image_id` to Drive.

# CAVEAT: Teacher logits generated on training images are in-sample predictions
# and are systematically overconfident compared to held-out validation/test images.
# Use temperature scaling (train.distill.T) and soft/hard mixing (train.distill.alpha)
# when distilling into student models, and select checkpoints strictly on eyepacs_val.

Usage:
    python scripts/make_teacher_logits.py --teacher-run convnext_tiny_referable_s384_seed42
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.data.cache import compute_cache_tag, sync_image_cfg_from_cache_tag
from basira.data.dataset import CachedFundusDataset
from basira.eval.inference import build_and_load_model, load_eval_checkpoint, run_inference
from scripts.train import load_training_dataframe, normalize_training_sources


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate offline teacher logits on un-augmented training images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--teacher-run",
        type=str,
        required=True,
        help="Teacher run name used to locate checkpoint and default output dir.",
    )
    parser.add_argument("--ckpt", type=str, default="best.pt", help="Checkpoint filename or path.")
    parser.add_argument("--model", type=str, default=None, help="Optional timm backbone override.")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["eyepacs_train"],
        help="Training sources to score (e.g. --sources eyepacs_train aptos_train).",
    )
    parser.add_argument(
        "--cache-tag",
        type=str,
        default=None,
        help="Optional teacher cache tag override (auto-detected from teacher checkpoint by default).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Destination file path on Drive (.csv, .json, or .pt). Default: <reports>/<teacher-run>/teacher_logits.csv",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker count override.")
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu').")
    parser.add_argument("--subset", type=int, default=None, help="Optional subset size for smoke tests.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for optional --subset sampling.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides.")
    return parser.parse_args(argv)


def resolve_teacher_checkpoint_path(args: argparse.Namespace, cfg: DictConfig) -> pathlib.Path:
    """Locate the trained teacher checkpoint file."""
    ckpt_arg = pathlib.Path(args.ckpt)
    if ckpt_arg.exists():
        return ckpt_arg
    run_name = args.teacher_run.strip()
    candidates = [
        pathlib.Path(cfg.output.checkpoints) / run_name / args.ckpt,
        _REPO_ROOT / "checkpoints" / run_name / args.ckpt,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Teacher checkpoint '{args.ckpt}' not found for run '{run_name}'. Checked:\n"
        + "\n".join(f"  - {c}" for c in candidates)
    )


def configure_teacher_cache(
    cfg: DictConfig,
    ckpt: dict[str, Any],
    explicit_cache_tag: Optional[str] = None,
    cli_overrides: Optional[list[str]] = None,
) -> DictConfig:
    """
    Configure cfg to match the teacher's exact Stage-1 cache resolution/settings.
    """
    overrides = cli_overrides or []
    has_cli_image_override = any(
        o.startswith(("image.", "output.cache_tag=", "cache_tag=")) for o in overrides
    )

    if explicit_cache_tag:
        cfg.output.cache_tag = str(explicit_cache_tag).strip()
        sync_image_cfg_from_cache_tag(cfg)
    elif not has_cli_image_override:
        ablation = ckpt.get("ablation", {}) if isinstance(ckpt, dict) else {}
        ckpt_cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        ckpt_tag = ablation.get("cache_tag")
        if ckpt_tag:
            cfg.output.cache_tag = str(ckpt_tag).strip()
            sync_image_cfg_from_cache_tag(cfg)
        elif isinstance(ckpt_cfg, dict) and ckpt_cfg.get("image"):
            img_sec = ckpt_cfg["image"]
            if img_sec.get("size") is not None:
                cfg.image.size = int(img_sec["size"])
            if img_sec.get("apply_clahe") is not None:
                cfg.image.apply_clahe = bool(img_sec["apply_clahe"])
    else:
        sync_image_cfg_from_cache_tag(cfg)
    return cfg


def save_teacher_logits_atomic(
    df_logits: pd.DataFrame,
    output_path: pathlib.Path,
    metadata: Optional[dict[str, Any]] = None,
) -> pathlib.Path:
    """
    Atomically write teacher logits keyed by `image_id` to Drive (.csv, .json, or .pt).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".tmp_{os.getpid()}_{output_path.name}"
    suffix = output_path.suffix.lower()

    if suffix == ".json":
        mapping = {
            str(r["image_id"]): float(r["teacher_logit"])
            for _, r in df_logits.iterrows()
        }
        payload = {"metadata": metadata or {}, "logits": mapping}
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    elif suffix in (".pt", ".pth"):
        mapping = {
            str(r["image_id"]): float(r["teacher_logit"])
            for _, r in df_logits.iterrows()
        }
        torch.save({"metadata": metadata or {}, "logits": mapping}, tmp_path)
    else:
        # Default CSV format (keyed by image_id)
        df_logits.to_csv(tmp_path, index=False)

    os.replace(tmp_path, output_path)
    return output_path


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.set:
        apply_overrides(cfg, args.set)

    teacher_run = args.teacher_run.strip()
    ckpt_path = resolve_teacher_checkpoint_path(args, cfg)
    ckpt_peek = load_eval_checkpoint(ckpt_path, map_location="cpu")
    configure_teacher_cache(
        cfg,
        ckpt=ckpt_peek if isinstance(ckpt_peek, dict) else {},
        explicit_cache_tag=args.cache_tag,
        cli_overrides=args.set,
    )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    norm_sources = normalize_training_sources(args.sources)
    teacher_tag = compute_cache_tag(cfg)

    model, ckpt_meta = build_and_load_model(
        ckpt_path, device=device, backbone_override=args.model, cfg=cfg
    )

    # CAVEAT: Teacher logits generated on training images are in-sample predictions
    # and are systematically overconfident compared to unseen validation/test sets.
    df_train, source_counts = load_training_dataframe(norm_sources, cfg)
    if args.subset is not None and args.subset < len(df_train):
        df_train = df_train.sample(args.subset, random_state=args.seed).reset_index(drop=True)

    # Deduplicate by image_id if any overlap exists, keeping order
    df_train = df_train.drop_duplicates(subset=["image_id"]).reset_index(drop=True)

    # CRITICAL: train=False ensures strictly un-augmented images at teacher's resolution
    teacher_ds = CachedFundusDataset(
        df_train,
        cfg=cfg,
        train=False,
        task="referable",
        check_files=True,
    )
    num_workers = args.num_workers if args.num_workers is not None else int(cfg.training.num_workers)
    loader = DataLoader(
        teacher_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    print("=" * 75)
    print("Basira AI — Offline Teacher Logits Generation")
    print(f"Teacher Run    : {teacher_run}")
    print(f"Checkpoint     : {ckpt_path}")
    print(f"Teacher Cache  : {teacher_tag} ({int(cfg.image.size)}x{int(cfg.image.size)})")
    print(f"Train Sources  : {norm_sources} ({source_counts})")
    print(f"Images N       : {len(df_train):,} (un-augmented)")
    print(f"Device         : {device}")
    print("=" * 75)

    logits, _ = run_inference(model, loader, device)
    if not np.all(np.isfinite(logits)):
        n_bad = int(np.sum(~np.isfinite(logits)))
        raise RuntimeError(f"Non-finite teacher logits detected ({n_bad}/{len(logits)}).")

    df_out = pd.DataFrame({
        "image_id": df_train["image_id"].astype(str).values,
        "source": df_train["source"].astype(str).values,
        "grade": df_train["grade"].astype(int).values,
        "teacher_logit": logits.astype(np.float64),
    })

    out_path = (
        pathlib.Path(args.output)
        if args.output
        else pathlib.Path(cfg.output.reports) / teacher_run / "teacher_logits.csv"
    )
    meta = {
        "teacher_run": teacher_run,
        "teacher_checkpoint": str(ckpt_path),
        "teacher_cache_tag": teacher_tag,
        "teacher_input_size": int(cfg.image.size),
        "sources": norm_sources,
        "n_images": len(df_out),
        "note": "Teacher logits on training images are overconfident (in-sample predictions).",
    }
    saved = save_teacher_logits_atomic(df_out, out_path, metadata=meta)
    print(f"✓ Saved {len(df_out):,} teacher logits atomically to: {saved}")


if __name__ == "__main__":
    main()
