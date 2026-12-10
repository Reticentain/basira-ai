"""
scripts/train.py
================
Baseline training pipeline for Diabetic Retinopathy screening models.

Key features:
  - Timm backbones (efficientnet_b0, mobilenetv3_large_100)
  - Tasks: 'referable' (binary DR>=2 with pos_weight on train) or 'grade' (0-4 multiclass)
  - Evaluates on EyePACS validation set every epoch:
      * Validation Loss
      * ROC-AUC
      * Sensitivity at 90% Specificity (threshold calibrated strictly on val)
      * Expected Calibration Error (ECE)
      * Throughput (images/sec) and epoch duration
  - Atomic checkpoints: last.pt every epoch, best.pt by val AUC
  - Automatic resume (--resume) restoring model, optimizer, scheduler, scaler, RNG states
  - Early stopping with configurable patience (default 5)
  - run_info.json recording best metrics, selected threshold, active config, and git commit
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

# Ensure repo root and src/ are on sys.path
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.data.augmentations import get_aug_flags, is_flag_enabled
from basira.data.cache import (
    _STANDARD_TAG_RE,
    compute_cache_tag,
    get_current_git_commit,
    get_explicit_cache_tag,
    sync_image_cfg_from_cache_tag,
)
from basira.data.dataset import CachedFundusDataset
from basira.data.loaders import read_split_csv
from basira.data.splits import assert_no_patient_leakage
from basira.eval.metrics import (
    compute_auc,
    expected_calibration_error,
    quadratic_weighted_kappa,
    sensitivity_at_specificity,
)
from basira.models.backbone import (
    build_timm_model,
    resolve_timm_backbone_name,
    sanitize_backbone_for_run_name,
)


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Seed DataLoader worker processes deterministically."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def find_split_file(filename: str, cfg: DictConfig) -> pathlib.Path:
    """Locate a split CSV in Drive output or local reports/splits directory."""
    candidates = [
        pathlib.Path(cfg.output.splits) / filename,
        _REPO_ROOT / "reports" / "splits" / filename,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Split file '{filename}' not found. Checked:\n"
        + "\n".join(f"  - {p}" for p in candidates)
        + "\nPlease run scripts/create_splits.py first."
    )


def save_checkpoint_atomic(state: dict[str, Any], filepath: pathlib.Path) -> None:
    """Atomically save checkpoint using a temporary file and atomic replace."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = filepath.parent / f".tmp_{os.getpid()}_{filepath.name}"
    torch.save(state, tmp_path)
    os.replace(tmp_path, filepath)


def load_checkpoint(filepath: pathlib.Path | str, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """
    Load a checkpoint containing model weights, optimizer/scheduler states, and RNG states.

    Always loads with map_location="cpu" by default to ensure RNG state tensors remain on CPU
    (preventing TypeError: RNG state must be a torch.ByteTensor on CUDA runtimes).
    weights_only=False is explicitly specified because our checkpoints contain full
    Python dicts and NumPy RNG states (np.random.get_state()) required for deterministic
    resumption. These checkpoints are authored and saved exclusively by Basira AI on
    our own Google Drive / local storage.
    """
    return torch.load(filepath, map_location=map_location, weights_only=False)


def restore_rng_states(rng: dict[str, Any], device: torch.device) -> None:
    """
    Restore Python, NumPy, and PyTorch RNG states safely across CPU and CUDA.

    PyTorch requires torch.set_rng_state and torch.cuda.set_rng_state_all to receive
    CPU ByteTensors (torch.uint8). This converts torch_rng and each entry of cuda_rng
    with torch.as_tensor(x, dtype=torch.uint8).cpu() before restoring.
    """
    if not rng:
        return

    if "python_rng" in rng and rng["python_rng"] is not None:
        random.setstate(rng["python_rng"])

    if "numpy_rng" in rng and rng["numpy_rng"] is not None:
        np.random.set_state(rng["numpy_rng"])

    if "torch_rng" in rng and rng["torch_rng"] is not None:
        torch_state = torch.as_tensor(rng["torch_rng"], dtype=torch.uint8).cpu()
        torch.set_rng_state(torch_state)

    if device.type == "cuda" and torch.cuda.is_available() and rng.get("cuda_rng") is not None:
        cuda_states = [torch.as_tensor(x, dtype=torch.uint8).cpu() for x in rng["cuda_rng"]]
        torch.cuda.set_rng_state_all(cuda_states)


def is_cuda_oom(exc: BaseException) -> bool:
    """Return True if exception represents a CUDA out-of-memory condition."""
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "cudnn" in msg or isinstance(exc, RuntimeError))


def load_teacher_logits_map(logits_path: str | pathlib.Path) -> dict[str, float]:
    """
    Load per-image teacher logits keyed by `image_id` from .csv, .json, or .pt/.pth.

    # CAVEAT: Teacher logits generated on training images are in-sample predictions
    # and can be systematically overconfident compared to held-out data.
    """
    p = pathlib.Path(logits_path)
    if not p.exists():
        raise FileNotFoundError(f"Teacher logits file not found: {p}")

    suffix = p.suffix.lower()
    mapping: dict[str, float] = {}

    if suffix == ".json":
        with open(p, "r", encoding="utf-8") as f:
            payload = json.load(f)
        raw = payload.get("logits", payload) if isinstance(payload, dict) else {}
        mapping = {str(k).strip(): float(v) for k, v in raw.items()}
    elif suffix in (".pt", ".pth"):
        payload = torch.load(p, map_location="cpu", weights_only=False)
        raw = payload.get("logits", payload) if isinstance(payload, dict) else {}
        mapping = {str(k).strip(): float(v) for k, v in raw.items()}
    else:
        df_l = pd.read_csv(p, dtype={"image_id": str})
        if "image_id" not in df_l.columns or "teacher_logit" not in df_l.columns:
            raise ValueError(
                f"Teacher logits CSV '{p}' must contain columns ['image_id', 'teacher_logit']."
            )
        for _, row in df_l.iterrows():
            mapping[str(row["image_id"]).strip()] = float(row["teacher_logit"])

    if not mapping:
        raise ValueError(f"Teacher logits file '{p}' contained no entries.")

    bad = [k for k, v in mapping.items() if not np.isfinite(v)]
    if bad:
        raise ValueError(
            f"Teacher logits file '{p}' contains {len(bad)} non-finite logit(s) (e.g. {bad[:5]})."
        )
    return mapping


def compute_distillation_loss(
    student_logits: torch.Tensor,
    hard_targets: torch.Tensor,
    teacher_logits: torch.Tensor,
    hard_criterion: nn.Module,
    alpha: float = 0.5,
    temperature: float = 2.0,
) -> torch.Tensor:
    """
    Compute offline knowledge distillation loss:
      loss = (1 - alpha) * BCE(hard_labels, pos_weight)
             + alpha * BCE(student_logit / T, sigmoid(teacher_logit / T)) * T^2

    # CAVEAT: Teacher logits on training images are in-sample predictions and are
    # often overconfident; alpha and T soften their influence while eyepacs_val
    # hard labels govern model selection.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"Distillation alpha must be in [0, 1], got {alpha}")
    if temperature <= 0.0:
        raise ValueError(f"Distillation temperature T must be > 0, got {temperature}")

    s_logits = student_logits.view(-1)
    h_targets = hard_targets.view(-1)
    t_logits = teacher_logits.view(-1).to(device=s_logits.device, dtype=s_logits.dtype)

    loss_hard = hard_criterion(s_logits, h_targets)
    soft_targets = torch.sigmoid(t_logits / float(temperature))
    loss_kd = F.binary_cross_entropy_with_logits(
        s_logits / float(temperature),
        soft_targets,
    ) * (float(temperature) ** 2)

    return (1.0 - float(alpha)) * loss_hard + float(alpha) * loss_kd


def resolve_training_settings(
    cfg: DictConfig,
    cli_overrides: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Resolve opt-in memory/speed and distillation settings while preserving exact
    prior defaults when no new options are enabled.
    """
    overrides = cli_overrides or []
    train_cfg = cfg.get("train", None) if hasattr(cfg, "get") else None

    channels_last = False
    if train_cfg is not None and hasattr(train_cfg, "get"):
        channels_last = is_flag_enabled(train_cfg.get("channels_last", False))

    oom_fallback = False
    if train_cfg is not None and hasattr(train_cfg, "get"):
        oom_fallback = is_flag_enabled(train_cfg.get("oom_fallback", False))

    effective_batch_size = int(cfg.training.batch_size)
    accum_steps = int(cfg.training.get("accumulation_steps", 1))
    if train_cfg is not None and hasattr(train_cfg, "get") and train_cfg.get("accum_steps", None) is not None:
        accum_steps = int(train_cfg.get("accum_steps"))
    accum_steps = max(1, accum_steps)

    explicit_bs = any(
        o.split("=", 1)[0].strip() == "training.batch_size" for o in overrides if "=" in o
    )
    if accum_steps > 1 and not explicit_bs:
        micro_batch_size = max(1, effective_batch_size // accum_steps)
    else:
        micro_batch_size = effective_batch_size

    distill_cfg = train_cfg.get("distill", None) if (train_cfg is not None and hasattr(train_cfg, "get")) else None
    distill_logits_raw = distill_cfg.get("logits", None) if (distill_cfg is not None and hasattr(distill_cfg, "get")) else None
    distill_logits = (
        str(distill_logits_raw).strip()
        if distill_logits_raw is not None and str(distill_logits_raw).strip() not in ("", "none", "null")
        else None
    )
    distill_alpha = float(distill_cfg.get("alpha", 0.5)) if (distill_cfg is not None and hasattr(distill_cfg, "get")) else 0.5
    distill_T = float(distill_cfg.get("T", 2.0)) if (distill_cfg is not None and hasattr(distill_cfg, "get")) else 2.0

    return {
        "channels_last": channels_last,
        "accum_steps": accum_steps,
        "effective_batch_size": effective_batch_size,
        "micro_batch_size": micro_batch_size,
        "oom_fallback": oom_fallback,
        "distill_enabled": distill_logits is not None,
        "distill_logits": distill_logits,
        "distill_alpha": distill_alpha,
        "distill_T": distill_T,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    task: str,
    max_batches: Optional[int] = None,
    accum_steps: int = 1,
    channels_last: bool = False,
    distill_alpha: float = 0.5,
    distill_T: float = 2.0,
) -> tuple[float, float, float]:
    """
    Train for a single epoch with optional channels_last, gradient accumulation,
    and offline distillation.

    Returns
    -------
    avg_loss : float
    elapsed_time : float (seconds)
    images_per_sec : float
    """
    model.train()
    running_loss = 0.0
    total_samples = 0
    start_time = time.time()

    accum_steps = max(1, int(accum_steps))
    total_steps = len(loader)
    if max_batches is not None:
        total_steps = min(total_steps, int(max_batches))

    optimizer.zero_grad(set_to_none=True)

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        if len(batch) == 3:
            images, targets, teacher_logits = batch
        else:
            images, targets = batch
            teacher_logits = None

        if channels_last:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        batch_size = images.size(0)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            if teacher_logits is not None:
                if task != "referable":
                    raise ValueError("Offline distillation is only supported for task='referable'.")
                loss = compute_distillation_loss(
                    student_logits=logits,
                    hard_targets=targets,
                    teacher_logits=teacher_logits,
                    hard_criterion=criterion,
                    alpha=distill_alpha,
                    temperature=distill_T,
                )
            elif task == "referable":
                loss = criterion(logits.view(-1), targets.view(-1))
            else:
                loss = criterion(logits, targets)

        loss_scaled = loss / float(accum_steps) if accum_steps > 1 else loss
        scaler.scale(loss_scaled).backward()

        is_step_boundary = ((batch_idx + 1) % accum_steps == 0) or ((batch_idx + 1) >= total_steps)
        if is_step_boundary:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

    elapsed = max(1e-5, time.time() - start_time)
    avg_loss = running_loss / max(1, total_samples)
    img_per_sec = total_samples / elapsed
    return avg_loss, elapsed, img_per_sec


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    task: str,
    target_specificity: float = 0.90,
    max_batches: Optional[int] = None,
    channels_last: bool = False,
) -> dict[str, float]:
    """
    Evaluate model on validation set.

    Returns dictionary containing loss, AUC, sensitivity @ 90% spec, threshold, ECE, QWK.
    """
    model.eval()
    running_loss = 0.0
    total_samples = 0

    all_targets: list[float] = []
    all_probs: list[float] = []
    all_preds: list[int] = []

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images, targets = batch[0], batch[1]
        if channels_last:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        batch_size = images.size(0)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            if task == "referable":
                loss = criterion(logits.view(-1), targets.view(-1))
                probs = torch.sigmoid(logits.view(-1))
            else:
                loss = criterion(logits, targets)
                probs = torch.softmax(logits, dim=1)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

        if task == "referable":
            all_targets.extend(targets.view(-1).cpu().numpy().tolist())
            all_probs.extend(probs.view(-1).cpu().numpy().tolist())
        else:
            all_targets.extend(targets.view(-1).cpu().numpy().tolist())
            preds = torch.argmax(probs, dim=1)
            all_preds.extend(preds.view(-1).cpu().numpy().tolist())
            # For AUC on grade task, use prob of referable (grade >= 2)
            prob_ref = torch.sum(probs[:, 2:], dim=1)
            all_probs.extend(prob_ref.view(-1).cpu().numpy().tolist())

    val_loss = running_loss / max(1, total_samples)
    y_true = np.array(all_targets)
    y_prob = np.array(all_probs)

    # Compute binary metrics on referable target (grade >= 2)
    y_true_binary = (y_true >= 2).astype(int) if task == "grade" else y_true.astype(int)
    auc = compute_auc(y_true_binary, y_prob)
    sens, thresh = sensitivity_at_specificity(y_true_binary, y_prob, target_specificity=target_specificity)
    ece = expected_calibration_error(y_true_binary, y_prob, n_bins=10)

    qwk = float("nan")
    if task == "grade" and all_preds:
        qwk = quadratic_weighted_kappa(y_true, np.array(all_preds), num_classes=5)

    return {
        "val_loss": float(val_loss),
        "val_auc": float(auc),
        "val_sens_at_90spec": float(sens),
        "val_threshold": float(thresh),
        "val_ece": float(ece),
        "val_qwk": float(qwk),
    }


_SOURCE_ALIASES: dict[str, tuple[str, str]] = {
    "eyepacs_train": ("eyepacs_train", "eyepacs_train.csv"),
    "eyepacs": ("eyepacs_train", "eyepacs_train.csv"),
    "aptos_train": ("aptos_train", "aptos_train.csv"),
    "aptos": ("aptos_train", "aptos_train.csv"),
}


def normalize_training_sources(sources: Optional[list[str]]) -> list[str]:
    """
    Validate and normalize --sources training split identifiers.
    Only training splits ('eyepacs_train', 'aptos_train') are permitted.
    """
    if not sources:
        return ["eyepacs_train"]
    normalized: list[str] = []
    for raw in sources:
        key = str(raw).strip().lower()
        if key not in _SOURCE_ALIASES:
            raise ValueError(
                f"Unsupported training source '{raw}'. "
                "Allowed training sources: 'eyepacs_train', 'aptos_train'. "
                "Validation/test splits must never be used for training."
            )
        canonical, _ = _SOURCE_ALIASES[key]
        if canonical not in normalized:
            normalized.append(canonical)
    return normalized


def load_training_dataframe(
    sources: list[str],
    cfg: DictConfig,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load and concatenate training split CSVs for the requested sources."""
    norm_sources = normalize_training_sources(sources)
    dfs: list[pd.DataFrame] = []
    counts: dict[str, int] = {}
    for src in norm_sources:
        _, split_filename = _SOURCE_ALIASES[src]
        df_s = read_split_csv(find_split_file(split_filename, cfg))
        if "source" not in df_s.columns:
            df_s["source"] = "eyepacs_train" if src == "eyepacs_train" else "aptos"
        counts[src] = len(df_s)
        dfs.append(df_s)
    df_train = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0].reset_index(drop=True)
    return df_train, counts


def verify_training_leakage(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    cfg: DictConfig,
) -> None:
    """Ensure zero patient overlap with eyepacs_val (and no image overlap with aptos val/test)."""
    ep_train_mask = df_train["source"].astype(str).str.lower().str.startswith("eyepacs")
    ep_train_pids = [
        str(p) for p in df_train.loc[ep_train_mask, "patient_id"].tolist()
        if p is not None and str(p).strip() not in ("", "nan", "None")
    ]
    ep_val_pids = [
        str(p) for p in df_val["patient_id"].tolist()
        if p is not None and str(p).strip() not in ("", "nan", "None")
    ]
    assert_no_patient_leakage({
        "train": ep_train_pids,
        "val": ep_val_pids,
    })

    apt_train_mask = df_train["source"].astype(str).str.lower().str.startswith("aptos")
    if bool(apt_train_mask.any()):
        apt_train_ids = df_train.loc[apt_train_mask, "image_id"].astype(str).tolist()
        split_groups: dict[str, list[str]] = {"aptos_train": apt_train_ids}
        for holdout_name in ("aptos_val.csv", "aptos_test.csv"):
            try:
                df_h = read_split_csv(find_split_file(holdout_name, cfg))
                split_groups[holdout_name.replace(".csv", "")] = df_h["image_id"].astype(str).tolist()
            except FileNotFoundError:
                pass
        if len(split_groups) > 1:
            assert_no_patient_leakage(split_groups)


def resolve_run_name(
    model: str,
    task: str,
    seed: int,
    cfg: DictConfig,
    sources: list[str],
    explicit_run_name: Optional[str] = None,
) -> str:
    """
    Resolve the run name, encoding active ablation dimensions when not explicitly
    overridden by --run-name.
    """
    norm_sources = normalize_training_sources(sources)
    colour_on, robust_on = get_aug_flags(cfg)
    size = int(cfg.image.size)
    apply_clahe = bool(cfg.image.apply_clahe)
    explicit_tag = get_explicit_cache_tag(cfg)

    ablation_tokens: list[str] = []
    if size != 256:
        ablation_tokens.append(f"s{size}")
    if not apply_clahe:
        ablation_tokens.append("noclahe")
    if explicit_tag:
        # Check if explicit tag carries non-standard details beyond s{size} / noclahe
        clean_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", explicit_tag)
        m_std = _STANDARD_TAG_RE.match(explicit_tag)
        if not m_std or ("clip" in clean_tag and "clip2.0_grid8x8" not in clean_tag):
            ablation_tokens.append(clean_tag)
    if norm_sources != ["eyepacs_train"]:
        src_tok = "_".join(s.replace("_train", "") for s in norm_sources)
        ablation_tokens.append(src_tok)
    if colour_on:
        ablation_tokens.append("augcolour")
    if robust_on:
        ablation_tokens.append("augrobust")

    settings = resolve_training_settings(cfg)
    if settings["distill_enabled"]:
        ablation_tokens.append(f"kd_a{settings['distill_alpha']}_T{settings['distill_T']}")

    if explicit_run_name is not None:
        if ablation_tokens:
            missing = [t for t in ablation_tokens if t not in explicit_run_name]
            if missing:
                print(
                    f"[WARNING] Explicit --run-name '{explicit_run_name}' does not include "
                    f"active ablation token(s) {missing}."
                )
        return explicit_run_name

    model_short = sanitize_backbone_for_run_name(model)

    parts = [model_short, task, *ablation_tokens, f"seed{seed}"]
    return "_".join(parts)


def build_train_val_loaders(
    train_dataset: CachedFundusDataset,
    val_dataset: CachedFundusDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders with deterministic worker seeding."""
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(train_dataset) >= batch_size),
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker,
        generator=gen,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    return train_loader, val_loader


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Basira AI Baseline Training")
    parser.add_argument("--run-name", type=str, default=None, help="Name for this run / checkpoint dir.")
    parser.add_argument("--task", type=str, choices=["referable", "grade"], default="referable")
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet_b0",
        help="Any timm backbone (e.g. 'efficientnet_b0', 'efficientnet_b2', 'efficientnet_b3', 'mobilenetv3_large_100', 'convnext_tiny').",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["eyepacs_train"],
        help="Training data source(s), e.g. --sources eyepacs_train aptos_train (always selects on eyepacs_val).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        help="Config overrides as key=value pairs (e.g. training.epochs=2, train.channels_last=true, train.accum_steps=2, train.oom_fallback=true, train.distill.logits=...).",
    )
    parser.add_argument("--subset", type=int, default=None, help="Train/val subset size for smoke tests.")
    parser.add_argument("--max-batches", type=int, default=None, help="Max batches per epoch for smoke tests.")
    parser.add_argument("--resume", action="store_true", help="Auto-resume from last.pt in run checkpoint dir.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config()

    # Apply CLI key=value overrides to config and sync image cfg if cache_tag was set
    if args.set:
        apply_overrides(cfg, args.set)
    sync_image_cfg_from_cache_tag(cfg)

    # Resolve backbone & record on cfg so checkpoints always preserve exact backbone
    timm_name = resolve_timm_backbone_name(args.model)
    cfg.model.backbone = timm_name

    # Resolve seed
    seed = args.seed if args.seed is not None else int(cfg.seeds.global_seed)
    seed_everything(seed)

    norm_sources = normalize_training_sources(args.sources)
    colour_on, robust_on = get_aug_flags(cfg)
    active_cache_tag = compute_cache_tag(cfg)
    train_settings = resolve_training_settings(cfg, cli_overrides=args.set)

    channels_last = bool(train_settings["channels_last"])
    accum_steps = int(train_settings["accum_steps"])
    effective_batch_size = int(train_settings["effective_batch_size"])
    micro_batch_size = int(train_settings["micro_batch_size"])
    oom_fallback = bool(train_settings["oom_fallback"])
    distill_logits_path = train_settings["distill_logits"]
    distill_alpha = float(train_settings["distill_alpha"])
    distill_T = float(train_settings["distill_T"])

    # Resolve run name (encoding ablation when --run-name is omitted)
    run_name = resolve_run_name(
        model=timm_name,
        task=args.task,
        seed=seed,
        cfg=cfg,
        sources=norm_sources,
        explicit_run_name=args.run_name,
    )

    ckpt_dir = pathlib.Path(cfg.output.checkpoints) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_pt_path = ckpt_dir / "last.pt"

    # Peek checkpoint early on --resume so OOM-adjusted micro_batch_size / accum_steps persist
    resumed_ckpt: Optional[dict[str, Any]] = None
    if args.resume and last_pt_path.exists():
        print(f"Loading checkpoint for resume: {last_pt_path}")
        resumed_ckpt = load_checkpoint(last_pt_path, map_location="cpu")
        if "micro_batch_size" in resumed_ckpt and "accum_steps" in resumed_ckpt:
            micro_batch_size = int(resumed_ckpt["micro_batch_size"])
            accum_steps = int(resumed_ckpt["accum_steps"])

    print("=" * 70)
    print("BASIRA AI — Training Baseline / Ablation")
    print(f"Run name        : {run_name}")
    print(f"Model backbone  : {timm_name} (pretrained={bool(cfg.model.pretrained)})")
    print(f"Task            : {args.task}")
    print(f"Cache tag       : {active_cache_tag}")
    print(f"Train sources   : {norm_sources}")
    print(f"Val selection   : eyepacs_val ONLY")
    print(f"Augmentations   : colour={'on' if colour_on else 'off'}, robust={'on' if robust_on else 'off'}")
    print(f"Memory / Speed  : channels_last={channels_last}, micro_batch={micro_batch_size}, accum_steps={accum_steps} (eff={micro_batch_size * accum_steps}), oom_fallback={oom_fallback}")
    if distill_logits_path:
        print(f"Distillation    : ON (logits={distill_logits_path}, alpha={distill_alpha}, T={distill_T})")
    else:
        print("Distillation    : OFF")
    print(f"Random seed     : {seed}")
    print(f"Checkpoint dir  : {ckpt_dir}")
    print(f"Device available: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 70)

    # 1. Load splits (requested training sources + eyepacs_val ONLY for model selection)
    df_train, source_counts = load_training_dataframe(norm_sources, cfg)
    df_val = read_split_csv(find_split_file("eyepacs_val.csv", cfg))

    # Assert no patient/image leakage against validation or holdout splits
    verify_training_leakage(df_train, df_val, cfg)

    if args.subset is not None:
        print(f"Subsetting data for smoke testing: {args.subset} train images...")
        if len(norm_sources) > 1 and args.subset < len(df_train):
            per_src_n = max(1, args.subset // len(norm_sources))
            parts = []
            for _, grp in df_train.groupby("source", sort=False):
                parts.append(grp.sample(min(per_src_n, len(grp)), random_state=seed))
            df_train = pd.concat(parts, ignore_index=True).head(args.subset).reset_index(drop=True)
        else:
            df_train = df_train.sample(min(args.subset, len(df_train)), random_state=seed).reset_index(drop=True)
        val_sub = max(10, args.subset // 4)
        df_val = df_val.sample(min(val_sub, len(df_val)), random_state=seed).reset_index(drop=True)

    src_summary = ", ".join(f"{k}={v}" for k, v in source_counts.items())
    print(f"Dataset split sizes: Train={len(df_train)} ({src_summary}), Val(eyepacs_val)={len(df_val)}")

    # Optional offline distillation teacher logits (student uses its own cache & augmentations)
    teacher_logits_map: Optional[dict[str, float]] = None
    if distill_logits_path:
        teacher_logits_map = load_teacher_logits_map(distill_logits_path)
        print(f"Loaded {len(teacher_logits_map):,} offline teacher logits from: {distill_logits_path}")

    # 2. Build Datasets & DataLoaders
    train_dataset = CachedFundusDataset(
        df_train,
        cfg=cfg,
        train=True,
        task=args.task,
        teacher_logits=teacher_logits_map,
    )
    val_dataset = CachedFundusDataset(df_val, cfg=cfg, train=False, task=args.task)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = int(cfg.training.num_workers)

    train_loader, val_loader = build_train_val_loaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=micro_batch_size,
        num_workers=num_workers,
        device=device,
        seed=seed,
    )

    # 3. Model setup via timm (preserving ImageNet pretrained weights when configured)
    num_classes = 1 if args.task == "referable" else 5
    model = build_timm_model(
        backbone=timm_name,
        pretrained=bool(cfg.model.pretrained),
        num_classes=num_classes,
    )
    if channels_last:
        model = model.to(device=device, memory_format=torch.channels_last)
    else:
        model.to(device)

    # 4. Criterion with train-only pos_weight
    if args.task == "referable":
        train_grades = df_train["grade"].values
        n_pos = int(np.sum(train_grades >= 2))
        n_neg = int(np.sum(train_grades < 2))
        pos_weight_val = (n_neg / max(1, n_pos)) if n_pos > 0 else 1.0
        pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        print(f"Referable class balance (train only): pos={n_pos}, neg={n_neg}, pos_weight={pos_weight_val:.4f}")
    else:
        criterion = nn.CrossEntropyLoss()

    # 5. Optimizer & Scheduler
    lr = float(cfg.training.learning_rate)
    wd = float(cfg.training.weight_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    epochs = int(cfg.training.epochs)
    sched_type = str(cfg.training.get("scheduler", "cosine")).lower()
    if sched_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    use_amp = bool(cfg.training.use_amp) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_auc = -1.0
    best_threshold = 0.5
    best_epoch = 0
    patience = int(cfg.training.get("early_stopping_patience", 5))
    epochs_no_improve = 0

    # 6. Auto-resume from last.pt if requested
    if resumed_ckpt is not None:
        ckpt = resumed_ckpt
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_auc = float(ckpt.get("best_metric", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_threshold = float(ckpt.get("best_threshold", 0.5))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))

        # Restore RNG states safely across CPU and CUDA
        if "rng_states" in ckpt and ckpt["rng_states"] is not None:
            restore_rng_states(ckpt["rng_states"], device=device)

        print(
            f"Resumed from epoch {start_epoch - 1}. Current best val AUC: {best_val_auc:.4f} "
            f"(epoch {best_epoch}), early stopping counter: {epochs_no_improve}/{patience}"
        )

    metrics_csv_path = ckpt_dir / "metrics.csv"
    if not metrics_csv_path.exists():
        with open(metrics_csv_path, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss,val_auc,val_sens_at_90spec,val_threshold,val_ece,val_qwk,lr,epoch_time_sec,img_per_sec\n")

    # 7. Training Loop
    print("\nStarting training loop...")
    for epoch in range(start_epoch, epochs + 1):
        curr_lr = optimizer.param_groups[0]["lr"]
        print(f"\n--- Epoch {epoch}/{epochs} (lr: {curr_lr:.2e}) ---")

        while True:
            try:
                train_loss, epoch_time, img_per_sec = train_one_epoch(
                    model=model,
                    loader=train_loader,
                    criterion=criterion,
                    optimizer=optimizer,
                    scaler=scaler,
                    device=device,
                    use_amp=use_amp,
                    task=args.task,
                    max_batches=args.max_batches,
                    accum_steps=accum_steps,
                    channels_last=channels_last,
                    distill_alpha=distill_alpha,
                    distill_T=distill_T,
                )

                val_metrics = evaluate(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    device=device,
                    use_amp=use_amp,
                    task=args.task,
                    target_specificity=float(cfg.evaluation.target_specificity),
                    max_batches=args.max_batches,
                    channels_last=channels_last,
                )
                break
            except RuntimeError as exc:
                if oom_fallback and is_cuda_oom(exc) and micro_batch_size > 1:
                    new_micro_batch = max(1, micro_batch_size // 2)
                    new_accum = max(1, int(round(effective_batch_size / float(new_micro_batch))))
                    print(
                        f"[OOM FALLBACK] Out of memory at micro-batch={micro_batch_size} "
                        f"(accum_steps={accum_steps}). Reducing micro-batch -> {new_micro_batch} "
                        f"with accum_steps={new_accum} (effective batch={new_micro_batch * new_accum}) "
                        f"and retrying epoch {epoch}."
                    )
                    micro_batch_size = new_micro_batch
                    accum_steps = new_accum
                    optimizer.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    train_loader, val_loader = build_train_val_loaders(
                        train_dataset=train_dataset,
                        val_dataset=val_dataset,
                        batch_size=micro_batch_size,
                        num_workers=num_workers,
                        device=device,
                        seed=seed + epoch,
                    )
                else:
                    raise

        val_auc = val_metrics["val_auc"]
        val_loss = val_metrics["val_loss"]
        val_sens = val_metrics["val_sens_at_90spec"]
        val_thresh = val_metrics["val_threshold"]
        val_ece = val_metrics["val_ece"]
        val_qwk = val_metrics["val_qwk"]

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_auc if not np.isnan(val_auc) else -val_loss)
        else:
            scheduler.step()

        print(
            f"Epoch {epoch:02d} Summary: "
            f"Train Loss={train_loss:.4f} | "
            f"Val Loss={val_loss:.4f} | "
            f"Val AUC={val_auc:.4f} | "
            f"Sens@90%Spec={val_sens:.4f} (thresh={val_thresh:.4f}) | "
            f"ECE={val_ece:.4f} | "
            f"{img_per_sec:.1f} img/s ({epoch_time:.1f}s)"
        )

        # Append to metrics.csv
        with open(metrics_csv_path, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch},{train_loss:.6f},{val_loss:.6f},{val_auc:.6f},"
                f"{val_sens:.6f},{val_thresh:.6f},{val_ece:.6f},{val_qwk:.6f},"
                f"{curr_lr:.6e},{epoch_time:.2f},{img_per_sec:.2f}\n"
            )

        # Check if validation AUC improved
        improved = False
        if not np.isnan(val_auc) and val_auc > best_val_auc:
            best_val_auc = val_auc
            best_threshold = val_thresh
            best_epoch = epoch
            epochs_no_improve = 0
            improved = True
        else:
            epochs_no_improve += 1

        # Checkpoint state containing all training, model, early-stopping, and RNG states
        rng_states = {
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if (device.type == "cuda" and torch.cuda.is_available()) else None,
        }

        ablation_meta = {
            "backbone": timm_name,
            "cache_tag": active_cache_tag,
            "image_size": int(cfg.image.size),
            "apply_clahe": bool(cfg.image.apply_clahe),
            "sources": norm_sources,
            "aug_colour": colour_on,
            "aug_robust": robust_on,
            "channels_last": channels_last,
            "accum_steps": accum_steps,
            "micro_batch_size": micro_batch_size,
            "effective_batch_size": micro_batch_size * accum_steps,
            "oom_fallback": oom_fallback,
            "distill": {
                "enabled": distill_logits_path is not None,
                "logits": distill_logits_path,
                "alpha": distill_alpha,
                "T": distill_T,
            },
            "val_selection_dataset": "eyepacs_val",
        }

        ckpt_state = {
            "epoch": epoch,
            "model": timm_name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "best_metric": best_val_auc,
            "best_epoch": best_epoch,
            "best_threshold": best_threshold,
            "epochs_no_improve": epochs_no_improve,
            "micro_batch_size": micro_batch_size,
            "accum_steps": accum_steps,
            "rng_states": rng_states,
            "config": OmegaConf.to_container(cfg, resolve=True),
            "task": args.task,
            "ablation": ablation_meta,
        }

        # Atomically save last.pt every epoch
        save_checkpoint_atomic(ckpt_state, last_pt_path)

        # Save best.pt and run_info.json if AUC improved
        if improved:
            save_checkpoint_atomic(ckpt_state, ckpt_dir / "best.pt")
            print(f"  ✓ New best model saved! (Val AUC: {best_val_auc:.4f} at epoch {epoch})")

            # Update run_info.json
            run_info = {
                "run_name": run_name,
                "git_commit": get_current_git_commit(),
                "task": args.task,
                "model": timm_name,
                "best_epoch": best_epoch,
                "best_val_auc": float(best_val_auc),
                "chosen_val_threshold": float(best_threshold),
                "epochs_no_improve": epochs_no_improve,
                "ablation": ablation_meta,
                "config": OmegaConf.to_container(cfg, resolve=True),
            }
            tmp_info = ckpt_dir / f".tmp_{os.getpid()}_run_info.json"
            with open(tmp_info, "w", encoding="utf-8") as f:
                json.dump(run_info, f, indent=2)
            os.replace(tmp_info, ckpt_dir / "run_info.json")
        else:
            if epochs_no_improve >= patience:
                print(f"\n[EARLY STOPPING] Validation AUC did not improve for {patience} consecutive epochs. Stopping.")
                break

    print("\n" + "=" * 70)
    print(f"Training completed. Best epoch: {best_epoch} with Val AUC: {best_val_auc:.4f}")
    print(f"Checkpoints and metrics saved in: {ckpt_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
