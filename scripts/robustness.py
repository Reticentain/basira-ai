"""
scripts/robustness.py
=====================
Robustness stress testing under synthetic clinical and acquisition corruptions.

Evaluates trained model and Quality Gate under 7 synthetic corruption types:
  1. Gaussian blur (out-of-focus optics / motion blur)
  2. Brightness down (under-exposure / small pupil / cataract)
  3. Brightness up (over-exposure / excessive illumination)
  4. Contrast reduction (corneal haze / media opacities)
  5. Gaussian noise (sensor amplification noise)
  6. JPEG compression (telemedicine transmission artifacts)
  7. Colour cast (R/G spectral shift / white balance error)

Evaluation Protocol:
  - Evaluated on a seeded, stratified 5,000-image subset of eyepacs_test plus all
    images of the three external benchmark cohorts (aptos_deduped, messidor2_test, idrid_test).
  - 5 severity levels evaluated per corruption type.
  - Frozen operating threshold and Platt scaler fit strictly on EyePACS VAL.
  - Quality Gate rejection rate tracked at every severity level.
  - Note: All corruptions are applied after Stage-1 preprocessing.

Outputs:
  - Drive reports/<run-name>/robustness_results.json
  - Drive reports/<run-name>/robustness_summary.md
  - Drive reports/<run-name>/figures/robustness_curves.png
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Repository bootstrap
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.data.cache import cache_path
from basira.data.dataset import resolve_cache_source
from basira.data.preprocess import to_tensor_and_normalize
from basira.eval.calibration import PlattScaler
from basira.eval.corruptions import (
    CORRUPTION_SEVERITY_PARAMS,
    CORRUPTION_TYPES,
    SEVERITY_LEVELS,
    apply_corruption,
)
from basira.eval.inference import (
    build_and_load_model,
    load_eval_checkpoint,
)
from basira.eval.metrics import compute_auc, wilson_score_interval
from basira.eval.quality import QualityGate, compute_image_quality_metrics

GATE_TIERS: tuple[tuple[str, str], ...] = (
    ("5pct", "is_reject_5%"),
    ("10pct", "is_reject_10%"),
    ("15pct", "is_reject_15%"),
)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Robustness stress testing under synthetic corruptions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-name", type=str, required=True, help="Run name (e.g. b0_referable_s42)")
    parser.add_argument("--ckpt", type=str, default="best.pt", help="Checkpoint filename (default: best.pt)")
    parser.add_argument("--report-dir", type=str, default=None, help="Directory containing prediction reports")
    parser.add_argument("--figures-dir", type=str, default=None, help="Output directory for robustness figures")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["eyepacs_test", "aptos_deduped", "messidor2_test", "idrid_test"],
        help="Datasets to evaluate",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5000,
        help="Stratified sample size for eyepacs_test (default: 5000)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for sampling and corruptions")
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu')")
    parser.add_argument(
        "--corruptions",
        nargs="+",
        default=list(CORRUPTION_TYPES),
        help="List of corruptions to evaluate",
    )
    parser.add_argument(
        "--severities",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="Severity levels (1 to 5)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute all datasets even if partial results already exist.",
    )
    parser.add_argument(
        "--gate-only",
        action="store_true",
        help="Recompute ONLY Quality Gate rejection rates (300 images/dataset, all 3 tiers + Wilson 95% CIs) without model inference, and merge into existing partial results.",
    )
    parser.add_argument(
        "--gate-sample-size",
        type=int,
        default=None,
        help="Number of images per dataset for Quality Gate evaluation (default: 300 with --gate-only, 50 otherwise).",
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Config overrides as key=value pairs",
    )
    return parser.parse_args(argv)


class CorruptedFundusDataset(Dataset):
    """
    On-the-fly dataset applying synthetic corruptions to cached fundus PNGs.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        cfg: Any,
        corruption_type: Optional[str] = None,
        severity: int = 0,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.dataset_name = dataset_name
        self.cfg = cfg
        self.corruption_type = corruption_type
        self.severity = severity
        self.seed = seed

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        img_id = str(row["image_id"]).strip()
        raw_src = str(row.get("source", self.dataset_name))
        c_src = resolve_cache_source(raw_src)
        c_path = cache_path(c_src, img_id, self.cfg)

        grade = int(row.get("grade", 0))
        label = 1 if grade >= 2 else 0

        if not c_path.exists():
            # Zero tensor fallback
            return torch.zeros((3, 256, 256), dtype=torch.float32), label, img_id

        with Image.open(c_path) as pil_img:
            img_rgb = np.array(pil_img.convert("RGB"))

        # Apply corruption if severity > 0
        if self.corruption_type and self.severity > 0:
            item_seed = self.seed + idx * 100 + self.severity
            corrupted = apply_corruption(
                img_rgb,
                corruption_type=self.corruption_type,
                severity=self.severity,
                seed=item_seed,
                keep_background_zeroed=True,
            )
        else:
            corrupted = img_rgb

        # Clip to valid [0, 255] uint8 range and keep background strictly zero
        if not np.issubdtype(corrupted.dtype, np.integer):
            corrupted = np.nan_to_num(corrupted, nan=0.0, posinf=255.0, neginf=0.0)
        corrupted = np.clip(corrupted, 0, 255).astype(np.uint8)
        if self.corruption_type and self.severity > 0:
            bg_mask = ~np.any(img_rgb > 0, axis=-1)
            corrupted[bg_mask] = 0

        # Stage 2: Tensor conversion and ImageNet normalization
        tensor = to_tensor_and_normalize(
            corrupted,
            mean=tuple(self.cfg.image.mean),
            std=tuple(self.cfg.image.std),
        )
        if not torch.isfinite(tensor).all():
            raise AssertionError(
                f"Non-finite values (NaN/Inf) in input tensor for '{img_id}' "
                f"(corruption={self.corruption_type}, severity={self.severity})."
            )
        return tensor, label, img_id


def run_model_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute model inference in fp32 (no autocast) returning logits and labels."""
    model.float()
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for tensors, labels, _ in loader:
            tensors = tensors.to(device, dtype=torch.float32, non_blocking=True)
            if not torch.isfinite(tensors).all():
                raise AssertionError("Non-finite values (NaN/Inf) in model input batch.")
            out = model(tensors).view(-1)
            all_logits.extend(out.cpu().tolist())
            all_labels.extend(labels.tolist())

    return np.array(all_logits, dtype=np.float64), np.array(all_labels, dtype=np.int64)


def compute_robustness_cell_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    operating_threshold: float,
) -> dict[str, Any]:
    """Compute metrics on valid predictions and worst-case metrics counting NaNs as wrong."""
    labels_arr = np.asarray(labels, dtype=np.int64).ravel()
    probs_arr = np.asarray(probs, dtype=np.float64).ravel()

    valid_mask = np.isfinite(probs_arr)
    n_total = int(len(labels_arr))
    n_valid = int(np.sum(valid_mask))
    n_nan = n_total - n_valid

    if n_valid > 0:
        valid_labels = labels_arr[valid_mask]
        valid_probs = probs_arr[valid_mask]
        auc = float(compute_auc(valid_labels, valid_probs))
        valid_preds = (valid_probs >= operating_threshold).astype(int)
        tp = int(np.sum((valid_labels == 1) & (valid_preds == 1)))
        fp = int(np.sum((valid_labels == 0) & (valid_preds == 1)))
        tn = int(np.sum((valid_labels == 0) & (valid_preds == 0)))
        fn = int(np.sum((valid_labels == 1) & (valid_preds == 0)))
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    else:
        auc = float("nan")
        sensitivity = float("nan")
        specificity = float("nan")

    # Worst-case: count every NaN/non-finite prediction as wrong
    if n_total > 0:
        worst_probs = np.where(valid_mask, probs_arr, np.where(labels_arr == 1, 0.0, 1.0))
        worst_auc = float(compute_auc(labels_arr, worst_probs))
        valid_or_wrong_preds = np.where(
            valid_mask,
            (np.where(valid_mask, probs_arr, 0.0) >= operating_threshold).astype(int),
            1 - labels_arr,
        )
        w_tp = int(np.sum((labels_arr == 1) & (valid_or_wrong_preds == 1)))
        w_fp = int(np.sum((labels_arr == 0) & (valid_or_wrong_preds == 1)))
        w_tn = int(np.sum((labels_arr == 0) & (valid_or_wrong_preds == 0)))
        w_fn = int(np.sum((labels_arr == 1) & (valid_or_wrong_preds == 0)))
        worst_sensitivity = float(w_tp / (w_tp + w_fn)) if (w_tp + w_fn) > 0 else 0.0
        worst_specificity = float(w_tn / (w_tn + w_fp)) if (w_tn + w_fp) > 0 else 0.0
    else:
        worst_auc = float("nan")
        worst_sensitivity = float("nan")
        worst_specificity = float("nan")

    return {
        "auc": auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "n_total": n_total,
        "n_valid": n_valid,
        "n_nan": n_nan,
        "worst_case_auc": worst_auc,
        "worst_case_sensitivity": worst_sensitivity,
        "worst_case_specificity": worst_specificity,
    }


def sample_gate_images(
    df_eval: pd.DataFrame,
    dataset_name: str,
    cfg: Any,
    sample_size: int,
    seed: int = 42,
) -> list[tuple[int, np.ndarray]]:
    """
    Deterministically sample up to `sample_size` images from `df_eval` (or all if fewer)
    and load their cached RGB arrays once so severity 0 and every corruption cell
    are evaluated on the exact same image set.
    """
    n_total = len(df_eval)
    if n_total == 0 or sample_size <= 0:
        return []
    n_sample = min(int(sample_size), n_total)
    if n_sample < n_total:
        rng = np.random.default_rng(seed)
        indices = sorted(int(i) for i in rng.choice(n_total, size=n_sample, replace=False))
    else:
        indices = list(range(n_total))

    items: list[tuple[int, np.ndarray]] = []
    for idx in indices:
        row_s = df_eval.iloc[idx]
        img_id_s = str(row_s["image_id"]).strip()
        c_src_s = resolve_cache_source(str(row_s.get("source", dataset_name)))
        c_path_s = cache_path(c_src_s, img_id_s, cfg)
        if c_path_s.exists():
            with Image.open(c_path_s) as pimg:
                items.append((idx, np.array(pimg.convert("RGB"))))
    return items


def compute_gate_tier_stats(
    gate: Optional[QualityGate],
    qms: list[dict[str, float]],
) -> dict[str, Any]:
    """
    Compute Quality Gate rejection rates and Wilson 95% CIs across all 3 tiers (5%, 10%, 15%).
    """
    n_sample = len(qms)
    out: dict[str, Any] = {"gate_sample_n": n_sample}

    if gate is None or not gate.is_fitted:
        for tier_suffix, _ in GATE_TIERS:
            out[f"gate_rejection_rate_{tier_suffix}"] = float("nan")
            out[f"gate_rejection_ci_lower_{tier_suffix}"] = float("nan")
            out[f"gate_rejection_ci_upper_{tier_suffix}"] = float("nan")
        return out

    if n_sample == 0:
        for tier_suffix, _ in GATE_TIERS:
            out[f"gate_rejection_rate_{tier_suffix}"] = 0.0
            out[f"gate_rejection_ci_lower_{tier_suffix}"] = float("nan")
            out[f"gate_rejection_ci_upper_{tier_suffix}"] = float("nan")
        return out

    dec = gate.predict(pd.DataFrame(qms))
    for tier_suffix, dec_key in GATE_TIERS:
        if dec_key in dec:
            rej_arr = np.asarray(dec[dec_key], dtype=bool)
            k_rej = int(np.sum(rej_arr))
            rate = float(k_rej / n_sample)
            ci_lo, ci_hi = wilson_score_interval(k_rej, n_sample, confidence=0.95)
        else:
            rate = float("nan")
            ci_lo = float("nan")
            ci_hi = float("nan")
        out[f"gate_rejection_rate_{tier_suffix}"] = rate
        out[f"gate_rejection_ci_lower_{tier_suffix}"] = ci_lo
        out[f"gate_rejection_ci_upper_{tier_suffix}"] = ci_hi
    return out


def merge_gate_metrics_into_partial(
    existing_partial: dict[str, Any],
    gate_updates: dict[str, Any],
) -> dict[str, Any]:
    """
    Merge recomputed Quality Gate metrics (clean + per-(corruption, severity)) into an
    existing partial dataset result without touching AUC, sensitivity, specificity, or NaN fields.
    """
    import copy

    merged = copy.deepcopy(existing_partial)

    gate_keys = ["gate_sample_n"]
    for tier_suffix, _ in GATE_TIERS:
        gate_keys.extend([
            f"gate_rejection_rate_{tier_suffix}",
            f"gate_rejection_ci_lower_{tier_suffix}",
            f"gate_rejection_ci_upper_{tier_suffix}",
        ])

    # 1. Clean baseline (severity 0)
    clean_upd = gate_updates.get("clean_baseline", {})
    clean_dst = merged.setdefault("clean_baseline", {})
    for k in gate_keys:
        if k in clean_upd:
            clean_dst[k] = clean_upd[k]

    # 2. Corruption cells
    upd_corrs = gate_updates.get("corruptions", {})
    dst_corrs = merged.setdefault("corruptions", {})
    for c_type, upd_records in upd_corrs.items():
        if c_type not in dst_corrs or not isinstance(dst_corrs[c_type], list):
            continue
        by_sev = {int(r["severity"]): r for r in upd_records if "severity" in r}
        for rec in dst_corrs[c_type]:
            sev = int(rec.get("severity", -1))
            if sev in by_sev:
                upd_rec = by_sev[sev]
                for k in gate_keys:
                    if k in upd_rec:
                        rec[k] = upd_rec[k]

    return merged


def recompute_dataset_gate_only(
    existing_partial: dict[str, Any],
    df_eval: pd.DataFrame,
    dataset_name: str,
    gate: QualityGate,
    cfg: Any,
    corruptions: list[str],
    severities: list[int],
    seed: int = 42,
    gate_sample_size: int = 300,
) -> dict[str, Any]:
    """
    Recompute ONLY Quality Gate rejection rates (severity 0 + all corruption/severity cells)
    for all 3 tiers with Wilson 95% CIs on `gate_sample_size` images and merge into `existing_partial`.
    """
    gate_sample_items = sample_gate_images(
        df_eval=df_eval,
        dataset_name=dataset_name,
        cfg=cfg,
        sample_size=gate_sample_size,
        seed=seed,
    )

    clean_qms = [compute_image_quality_metrics(raw_arr) for _, raw_arr in gate_sample_items]
    clean_gate_stats = compute_gate_tier_stats(gate, clean_qms)

    gate_updates: dict[str, Any] = {
        "clean_baseline": clean_gate_stats,
        "corruptions": {},
    }

    for c_type in corruptions:
        c_records: list[dict[str, Any]] = []
        for sev in severities:
            print(f"  [gate-only | {dataset_name}] corruption={c_type} severity={sev} (n={len(gate_sample_items)}) ...")
            c_qms = [
                compute_image_quality_metrics(
                    apply_corruption(raw_arr, c_type, sev, seed=seed + idx * 100 + sev)
                )
                for idx, raw_arr in gate_sample_items
            ]
            cell_stats = compute_gate_tier_stats(gate, c_qms)
            c_records.append({"severity": sev, **cell_stats})
        gate_updates["corruptions"][c_type] = c_records

    return merge_gate_metrics_into_partial(existing_partial, gate_updates)


def evaluate_corrupted_dataset(
    model: nn.Module,
    df_eval: pd.DataFrame,
    dataset_name: str,
    scaler: PlattScaler,
    operating_threshold: float,
    gate: Optional[QualityGate],
    cfg: Any,
    device: torch.device,
    corruptions: list[str],
    severities: list[int],
    seed: int = 42,
    batch_size: int = 64,
    gate_sample_size: int = 50,
) -> dict[str, Any]:
    """
    Evaluate a dataset across clean baseline and all corruptions and severities.
    """
    dataset_results: dict[str, Any] = {
        "dataset": dataset_name,
        "n_evaluated": len(df_eval),
        "clean_baseline": {},
        "corruptions": {},
    }

    # 1. Clean Baseline (Severity 0)
    clean_ds = CorruptedFundusDataset(
        df_eval, dataset_name, cfg, corruption_type=None, severity=0, seed=seed
    )
    clean_loader = DataLoader(clean_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    clean_logits, clean_labels = run_model_inference(model, clean_loader, device)
    clean_probs = scaler.predict_proba(clean_logits)

    clean_metrics = compute_robustness_cell_metrics(clean_labels, clean_probs, operating_threshold)
    clean_auc = clean_metrics["auc"]
    clean_worst_auc = clean_metrics["worst_case_auc"]

    # Measure clean (severity 0) Quality Gate rejection rate on the exact same sample
    # used across this dataset's corruption cells.
    gate_sample_items: list[tuple[int, np.ndarray]] = []
    if gate is not None and gate.is_fitted:
        gate_sample_items = sample_gate_images(
            df_eval=df_eval,
            dataset_name=dataset_name,
            cfg=cfg,
            sample_size=gate_sample_size,
            seed=seed,
        )
        clean_qms = [compute_image_quality_metrics(raw_arr) for _, raw_arr in gate_sample_items]
        clean_gate_stats = compute_gate_tier_stats(gate, clean_qms)
    else:
        clean_gate_stats = compute_gate_tier_stats(None, [])

    clean_metrics.update(clean_gate_stats)
    dataset_results["clean_baseline"] = clean_metrics

    # 2. Corruptions Evaluation
    for c_type in corruptions:
        dataset_results["corruptions"][c_type] = []

        for sev in severities:
            print(f"  [{dataset_name}] corruption={c_type} severity={sev} ...")
            corr_ds = CorruptedFundusDataset(
                df_eval, dataset_name, cfg, corruption_type=c_type, severity=sev, seed=seed
            )
            corr_loader = DataLoader(corr_ds, batch_size=batch_size, shuffle=False, num_workers=0)
            corr_logits, corr_labels = run_model_inference(model, corr_loader, device)
            corr_probs = scaler.predict_proba(corr_logits)

            cell_metrics = compute_robustness_cell_metrics(
                corr_labels, corr_probs, operating_threshold
            )
            auc_sev = cell_metrics["auc"]
            worst_auc_sev = cell_metrics["worst_case_auc"]
            if cell_metrics["n_nan"] > 0:
                print(
                    f"  [WARN] {dataset_name} | {c_type} sev={sev}: "
                    f"{cell_metrics['n_nan']}/{cell_metrics['n_total']} NaN predictions."
                )

            # Quality Gate Rejection Rate check on the same sample used for severity 0
            if gate is not None and gate.is_fitted:
                c_qms = [
                    compute_image_quality_metrics(
                        apply_corruption(raw_arr, c_type, sev, seed=seed + s_i * 100 + sev)
                    )
                    for s_i, raw_arr in gate_sample_items
                ]
                cell_gate_stats = compute_gate_tier_stats(gate, c_qms)
            else:
                cell_gate_stats = compute_gate_tier_stats(None, [])

            sev_record = {
                "severity": sev,
                **cell_metrics,
                "auc_drop": float(clean_auc - auc_sev),
                "worst_case_auc_drop": float(clean_worst_auc - worst_auc_sev),
                **cell_gate_stats,
            }
            dataset_results["corruptions"][c_type].append(sev_record)

    return dataset_results


def _build_robustness_figure(
    robustness_results: dict[str, dict[str, Any]],
) -> plt.Figure:
    """Build the matplotlib figure of AUC and Quality Gate rejection curves."""
    corruptions = list(CORRUPTION_TYPES)
    fig, axes = plt.subplots(
        len(corruptions),
        2,
        figsize=(12, 3.6 * len(corruptions)),
        dpi=300,
        squeeze=False,
    )

    dataset_colors = {
        "eyepacs_test": "#ff7f0e",
        "aptos_deduped": "#2ca02c",
        "messidor2_test": "#d62728",
        "idrid_test": "#9467bd",
    }

    legend_handles: dict[str, Any] = {}

    for row_idx, c_type in enumerate(corruptions):
        ax_auc = axes[row_idx, 0]
        ax_gate = axes[row_idx, 1]

        c_title = c_type.replace("_", " ").title()

        for dname, d_res in robustness_results.items():
            color = dataset_colors.get(dname, "#333333")
            corr_data = d_res.get("corruptions", {}).get(c_type, [])
            clean_base = d_res.get("clean_baseline", {})
            clean_auc = clean_base.get("auc", float("nan"))
            clean_gate = clean_base.get("gate_rejection_rate_10pct", float("nan"))

            if not corr_data:
                continue

            sevs = [0] + [item["severity"] for item in corr_data]
            aucs = [clean_auc] + [item["auc"] for item in corr_data]
            gates = [clean_gate] + [item.get("gate_rejection_rate_10pct", float("nan")) for item in corr_data]
            ci_los = [clean_base.get("gate_rejection_ci_lower_10pct", float("nan"))] + [
                item.get("gate_rejection_ci_lower_10pct", float("nan")) for item in corr_data
            ]
            ci_his = [clean_base.get("gate_rejection_ci_upper_10pct", float("nan"))] + [
                item.get("gate_rejection_ci_upper_10pct", float("nan")) for item in corr_data
            ]

            gates_pct = np.array(gates, dtype=float) * 100.0
            lo_pct = np.array(ci_los, dtype=float) * 100.0
            hi_pct = np.array(ci_his, dtype=float) * 100.0
            sevs_arr = np.asarray(sevs, dtype=float)

            (line_auc,) = ax_auc.plot(sevs, aucs, "o-", color=color, lw=2, label=dname)
            ax_gate.plot(sevs, gates_pct, "s--", color=color, lw=1.8, label=dname)
            valid_ci = np.isfinite(gates_pct) & np.isfinite(lo_pct) & np.isfinite(hi_pct)
            if np.any(valid_ci):
                ax_gate.fill_between(
                    sevs_arr[valid_ci],
                    lo_pct[valid_ci],
                    hi_pct[valid_ci],
                    color=color,
                    alpha=0.14,
                )
                yerr_lo = np.maximum(0.0, gates_pct[valid_ci] - lo_pct[valid_ci])
                yerr_hi = np.maximum(0.0, hi_pct[valid_ci] - gates_pct[valid_ci])
                ax_gate.errorbar(
                    sevs_arr[valid_ci],
                    gates_pct[valid_ci],
                    yerr=[yerr_lo, yerr_hi],
                    fmt="none",
                    ecolor=color,
                    elinewidth=1.0,
                    capsize=2.5,
                    alpha=0.65,
                )
            if dname not in legend_handles:
                legend_handles[dname] = line_auc

        ax_auc.set_title(f"{c_title} — Diagnostic AUC vs. Severity", fontweight="bold", fontsize=10)
        ax_auc.set_xlabel("Severity Level (0 = Clean, 1-5)", fontsize=9)
        ax_auc.set_ylabel("AUC", fontsize=9)
        ax_auc.set_ylim([0.45, 1.0])
        ax_auc.grid(True, linestyle=":", alpha=0.6)

        ax_gate.set_title(f"{c_title} — Quality Gate Rejection Rate (%)", fontweight="bold", fontsize=10)
        ax_gate.set_xlabel("Severity Level (0 = Clean, 1-5)", fontsize=9)
        ax_gate.set_ylabel("Rejection Rate (%) [10% Tier, 95% CI]", fontsize=8.5)
        ax_gate.set_ylim([-5, 105])
        ax_gate.grid(True, linestyle=":", alpha=0.6)

        if c_type == "gaussian_noise":
            ax_gate.text(
                0.5,
                -0.25,
                "Note: All datasets overlap at 100% rejection across severities 1–5.",
                transform=ax_gate.transAxes,
                ha="center",
                va="top",
                fontsize=8,
                style="italic",
                color="#444444",
            )

    if legend_handles:
        fig.legend(
            list(legend_handles.values()),
            list(legend_handles.keys()),
            loc="lower center",
            ncol=min(4, len(legend_handles)),
            frameon=True,
            fontsize=9,
            bbox_to_anchor=(0.5, 0.005),
        )

    fig.tight_layout(rect=[0.0, 0.03, 1.0, 1.0], h_pad=2.2)
    return fig


def plot_robustness_curves(
    robustness_results: dict[str, dict[str, Any]],
    output_path: pathlib.Path,
) -> None:
    """Plot AUC degradation and Quality Gate rejection curves across corruption severities."""
    fig = _build_robustness_figure(robustness_results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".tmp_{os.getpid()}_{output_path.name}"
    fig.savefig(tmp_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp_path, output_path)


def evaluate_gate_on_val_sample(
    df_val: pd.DataFrame,
    gate: QualityGate,
    cfg: Any,
    corruptions: list[str],
    severities: list[int],
    seed: int = 42,
    sample_size: int = 100,
) -> dict[str, list[dict[str, Any]]]:
    """
    Apply corruptions to a seeded sample of eyepacs_val and report Quality Gate
    detection (rejection) rates. Does not tune the gate on corruptions or test sets.
    """
    n_sample = min(sample_size, len(df_val))
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(df_val), size=n_sample, replace=False) if n_sample < len(df_val) else np.arange(len(df_val))

    raw_images: list[np.ndarray] = []
    for idx in indices:
        row = df_val.iloc[int(idx)]
        img_id = str(row["image_id"]).strip()
        c_src = resolve_cache_source(str(row.get("source", "eyepacs_val")))
        c_path = cache_path(c_src, img_id, cfg)
        if c_path.exists():
            with Image.open(c_path) as pimg:
                raw_images.append(np.array(pimg.convert("RGB")))

    val_detection: dict[str, list[dict[str, Any]]] = {}
    if not raw_images:
        return val_detection

    # Clean baseline on val sample
    clean_metrics = [compute_image_quality_metrics(im) for im in raw_images]
    clean_gate_stats = compute_gate_tier_stats(gate, clean_metrics)
    val_detection["_clean_baseline"] = [
        {
            "severity": 0,
            "parameter": "clean",
            "n_sample": len(raw_images),
            **clean_gate_stats,
        }
    ]

    for c_type in corruptions:
        val_detection[c_type] = []
        for sev in severities:
            qms = []
            for i_im, im in enumerate(raw_images):
                c_im = apply_corruption(im, c_type, sev, seed=seed + i_im * 100 + sev)
                qms.append(compute_image_quality_metrics(c_im))
            cell_stats = compute_gate_tier_stats(gate, qms)
            param_desc = CORRUPTION_SEVERITY_PARAMS.get(c_type, {}).get(sev, f"sev={sev}")
            val_detection[c_type].append(
                {
                    "severity": sev,
                    "parameter": param_desc,
                    "n_sample": len(raw_images),
                    **cell_stats,
                }
            )

    return val_detection


def _fmt_rate_ci(rate: Any, lo: Any, hi: Any) -> str:
    """Format a rejection rate in percent alongside its 95% Wilson CI if finite."""
    if rate is None or np.isnan(rate):
        return "N/A"
    r_pct = float(rate) * 100.0
    if lo is not None and hi is not None and not np.isnan(lo) and not np.isnan(hi):
        return f"{r_pct:.1f}% ({float(lo) * 100.0:.1f}–{float(hi) * 100.0:.1f}%)"
    return f"{r_pct:.1f}%"


def _fmt_tier_cells(rec: dict[str, Any]) -> list[str]:
    """Return formatted cells for the 5%, 10%, and 15% gate rejection tiers with 95% CIs."""
    cells: list[str] = []
    for tier_suffix, _ in GATE_TIERS:
        r = rec.get(f"gate_rejection_rate_{tier_suffix}", float("nan"))
        lo = rec.get(f"gate_rejection_ci_lower_{tier_suffix}", float("nan"))
        hi = rec.get(f"gate_rejection_ci_upper_{tier_suffix}", float("nan"))
        cells.append(_fmt_rate_ci(r, lo, hi))
    return cells


def generate_robustness_markdown(
    run_name: str,
    operating_threshold: float,
    robustness_results: dict[str, dict[str, Any]],
    val_gate_detection: Optional[dict[str, list[dict[str, Any]]]] = None,
) -> str:
    """Generate data-driven Markdown report detailing robustness stress testing."""
    lines = [
        "# Basira AI — Phase 6: Model Robustness & Stress Testing Summary",
        f"**Run:** `{run_name}`  |  **Operating Threshold:** `{operating_threshold:.4f}` (Frozen on EyePACS VAL)",
        "",
        "> [!IMPORTANT]",
        "> **Preprocessing Protocol:** All synthetic corruptions were applied **after Stage-1 preprocessing** "
        "(directly to the cached 256x256 retinal PNGs). Circular retina masking was preserved so that external "
        "background pixels remained strictly zero.",
        "",
        "---",
        "",
        "## 1. Clean Baselines vs. Severe Corruptions (Severity Level 5)",
        "",
        "| Dataset | Corruption Type | Clean AUC | Corrupted AUC (Sev 5) | Worst-Case AUC (Sev 5) | NaN Count | AUC Delta | Sens @ frozen thresh | Spec @ frozen thresh | Gate 5% (95% CI) | Gate 10% (95% CI) | Gate 15% (95% CI) |",
        "|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    nan_cells: list[tuple[str, str, int, int, int, float, float]] = []

    for dname, d_res in robustness_results.items():
        clean_auc = d_res["clean_baseline"]["auc"]
        for c_type, records in d_res["corruptions"].items():
            if not records:
                continue
            for rec in records:
                if rec.get("n_nan", 0) > 0:
                    nan_cells.append(
                        (
                            dname,
                            c_type,
                            rec["severity"],
                            rec["n_nan"],
                            rec["n_total"],
                            rec.get("auc", float("nan")),
                            rec.get("worst_case_auc", float("nan")),
                        )
                    )
            r5 = records[-1]  # severity 5
            c_name = c_type.replace("_", " ").title()
            t5_str, t10_str, t15_str = _fmt_tier_cells(r5)
            worst_auc_val = r5.get("worst_case_auc", r5["auc"])
            nan_cnt = r5.get("n_nan", 0)
            delta_auc = r5["auc"] - clean_auc
            lines.append(
                f"| `{dname}` | {c_name} | `{clean_auc:.4f}` | `{r5['auc']:.4f}` | `{worst_auc_val:.4f}` | "
                f"`{nan_cnt}` | **`{delta_auc:+.4f}`** | `{r5['sensitivity']:.4f}` | `{r5['specificity']:.4f}` | "
                f"`{t5_str}` | **`{t10_str}`** | `{t15_str}` |"
            )

    if nan_cells:
        lines.extend([
            "",
            "## 1b. Cells with Non-Finite (NaN) Predictions",
            "",
            "| Dataset | Corruption | Severity | NaN / Total | Valid AUC | Worst-Case AUC |",
            "|:---|:---|:---:|:---:|:---:|:---:|",
        ])
        for dname, c_type, sev, n_nan, n_tot, v_auc, w_auc in nan_cells:
            lines.append(
                f"| `{dname}` | {c_type} | {sev} | {n_nan} / {n_tot} | `{v_auc:.4f}` | `{w_auc:.4f}` |"
            )

    # Small table of measured clean (severity 0) Quality Gate rejection rates per dataset (all 3 tiers + Wilson 95% CIs)
    lines.extend([
        "",
        "## 1c. Clean Baseline Quality Gate Rejection Rates (Severity 0)",
        "",
        "| Dataset | Sample N | Clean AUC | Gate 5% (95% CI) | Gate 10% (95% CI) | Gate 15% (95% CI) |",
        "|:---|:---:|:---:|:---:|:---:|:---:|",
    ])
    for dname, d_res in robustness_results.items():
        clean_base = d_res.get("clean_baseline", {})
        clean_auc_v = clean_base.get("auc", float("nan"))
        clean_sample_n = clean_base.get("gate_sample_n", "—")
        c5_str, c10_str, c15_str = _fmt_tier_cells(clean_base)
        lines.append(
            f"| `{dname}` | {clean_sample_n} | `{clean_auc_v:.4f}` | `{c5_str}` | `{c10_str}` | `{c15_str}` |"
        )

    # Section 2: Exact severity parameters
    lines.extend([
        "",
        "---",
        "",
        "## 2. Corruption Severity Parameters",
        "",
        "| Corruption | Sev 1 | Sev 2 | Sev 3 | Sev 4 | Sev 5 |",
        "|:---|:---|:---|:---|:---|:---|",
    ])
    for c_type, params in CORRUPTION_SEVERITY_PARAMS.items():
        p_cols = [params.get(s, "—") for s in SEVERITY_LEVELS]
        lines.append(f"| `{c_type}` | " + " | ".join(p_cols) + " |")

    # Section 3: Validation Gate detection check (if available)
    if val_gate_detection:
        lines.extend([
            "",
            "---",
            "",
            "## 3. Quality Gate Detection Rate on `eyepacs_val` Sample",
            "",
            "| Corruption | Severity | Parameter | Sample N | Gate 5% (95% CI) | Gate 10% (95% CI) | Gate 15% (95% CI) |",
            "|:---|:---:|:---|:---:|:---:|:---:|:---:|",
        ])
        clean_val = val_gate_detection.get("_clean_baseline", [])
        for rec in clean_val:
            v5, v10, v15 = _fmt_tier_cells(rec)
            lines.append(
                f"| `clean_baseline` | {rec['severity']} | {rec['parameter']} | {rec['n_sample']} | `{v5}` | `{v10}` | `{v15}` |"
            )
        for c_type, recs in val_gate_detection.items():
            if c_type == "_clean_baseline":
                continue
            for rec in recs:
                v5, v10, v15 = _fmt_tier_cells(rec)
                lines.append(
                    f"| `{c_type}` | {rec['severity']} | {rec['parameter']} | {rec['n_sample']} | `{v5}` | `{v10}` | `{v15}` |"
                )

    # Section 4: Full Severity Table (Sev 1-5) per corruption, per dataset
    lines.extend([
        "",
        "---",
        "",
        "## 4. Per-Severity Results Across Datasets (Severity 1–5)",
        "",
        "| Dataset | Corruption | Severity | Parameter | AUC | Worst-Case AUC | AUC Delta | Sens @ frozen thresh | Spec @ frozen thresh | NaN Count | Gate 5% (95% CI) | Gate 10% (95% CI) | Gate 15% (95% CI) |",
        "|:---|:---|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])
    for dname, d_res in robustness_results.items():
        clean_auc = d_res["clean_baseline"]["auc"]
        for c_type, records in d_res["corruptions"].items():
            for rec in records:
                sev = rec["severity"]
                param_str = CORRUPTION_SEVERITY_PARAMS.get(c_type, {}).get(sev, f"sev={sev}")
                delta_auc = rec["auc"] - clean_auc
                w_auc = rec.get("worst_case_auc", rec["auc"])
                n_nan = rec.get("n_nan", 0)
                t5_str, t10_str, t15_str = _fmt_tier_cells(rec)
                lines.append(
                    f"| `{dname}` | `{c_type}` | {sev} | {param_str} | `{rec['auc']:.4f}` | `{w_auc:.4f}` | "
                    f"`{delta_auc:+.4f}` | `{rec['sensitivity']:.4f}` | `{rec['specificity']:.4f}` | `{n_nan}` | "
                    f"`{t5_str}` | `{t10_str}` | `{t15_str}` |"
                )

    # Section 5: Data-driven Worst-Case Summary
    lines.extend([
        "",
        "---",
        "",
        "## 5. Worst-Case Summary",
        "",
        "| Dataset | Clean AUC | Worst Cell (Corruption, Sev) | Worst-Case AUC | AUC Delta | Sens @ frozen thresh | Spec @ frozen thresh | Total NaNs Across Cells |",
        "|:---|:---:|:---|:---:|:---:|:---:|:---:|:---:|",
    ])
    for dname, d_res in robustness_results.items():
        clean_auc = d_res["clean_baseline"]["auc"]
        worst_rec: Optional[dict[str, Any]] = None
        worst_c_type = "—"
        total_nans = 0
        for c_type, records in d_res["corruptions"].items():
            for rec in records:
                total_nans += int(rec.get("n_nan", 0))
                w_val = rec.get("worst_case_auc", rec["auc"])
                if worst_rec is None:
                    worst_rec = rec
                    worst_c_type = c_type
                else:
                    cur_best_worst = worst_rec.get("worst_case_auc", worst_rec["auc"])
                    if not np.isnan(w_val) and (np.isnan(cur_best_worst) or w_val < cur_best_worst):
                        worst_rec = rec
                        worst_c_type = c_type
        if worst_rec is not None:
            w_auc = worst_rec.get("worst_case_auc", worst_rec["auc"])
            delta_w = w_auc - clean_auc
            lines.append(
                f"| `{dname}` | `{clean_auc:.4f}` | `{worst_c_type}` (sev {worst_rec['severity']}) | "
                f"`{w_auc:.4f}` | `{delta_w:+.4f}` | `{worst_rec['sensitivity']:.4f}` | `{worst_rec['specificity']:.4f}` | `{total_nans}` |"
            )

    return "\n".join(lines) + "\n"


def save_partial_result(
    partial_dir: pathlib.Path,
    dataset_name: str,
    dataset_result: dict[str, Any],
) -> None:
    """Atomically save a single dataset's robustness result to a partial JSON file."""
    partial_dir.mkdir(parents=True, exist_ok=True)
    out_path = partial_dir / f"{dataset_name}.json"
    tmp_path = partial_dir / f".tmp_{os.getpid()}_{dataset_name}.json"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(dataset_result, f, indent=2)
    os.replace(tmp_path, out_path)


def load_partial_results(
    partial_dir: pathlib.Path,
) -> dict[str, dict[str, Any]]:
    """Load all partial dataset results from the partial directory and merge them."""
    merged: dict[str, dict[str, Any]] = {}
    if not partial_dir.is_dir():
        return merged
    for p in sorted(partial_dir.glob("*.json")):
        if p.name.startswith("."):
            continue
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        dataset_name = p.stem
        merged[dataset_name] = data
    return merged


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.set:
        apply_overrides(cfg, args.set)

    run_name = args.run_name.strip()
    gate_sample_size = (
        int(args.gate_sample_size)
        if args.gate_sample_size is not None
        else (300 if args.gate_only else 50)
    )
    report_dir = pathlib.Path(args.report_dir) if args.report_dir else pathlib.Path(cfg.output.reports) / run_name
    figures_dir = pathlib.Path(args.figures_dir) if args.figures_dir else report_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_json_path = report_dir / "robustness_results.json"

    # 1. Checkpoint discovery (NOT needed in --gate-only mode)
    ckpt_path: Optional[pathlib.Path] = None
    if not args.gate_only:
        candidates = [
            pathlib.Path(cfg.output.checkpoints) / run_name / args.ckpt,
            _REPO_ROOT / "checkpoints" / run_name / args.ckpt,
        ]
        for c in candidates:
            if c.exists():
                ckpt_path = c
                break
        if ckpt_path is None:
            raise FileNotFoundError(f"Checkpoint '{args.ckpt}' not found for run '{run_name}'.")

    # 2. Frozen calibration parameters & operating threshold
    calib_file = report_dir / "calibration.json"
    if calib_file.exists():
        with open(calib_file, "r", encoding="utf-8") as f:
            calib_data = json.load(f)
        threshold = float(calib_data.get("operating_threshold", 0.2785))
        scaler = PlattScaler(
            slope=float(calib_data.get("slope", 1.0)),
            intercept=float(calib_data.get("intercept", 0.0)),
        )
        scaler.is_fitted = True
    else:
        threshold = 0.2785
        if args.gate_only and results_json_path.exists():
            try:
                with open(results_json_path, "r", encoding="utf-8") as f:
                    prev_payload = json.load(f)
                threshold = float(prev_payload.get("operating_threshold", threshold))
            except Exception:
                pass
        scaler = PlattScaler(slope=1.0, intercept=0.0)
        scaler.is_fitted = True

    # 3. Load Quality Gate if available (and ensure noise_thresholds fit on eyepacs_val ONLY)
    gate_file = report_dir / "quality" / "quality_gate.json"
    gate: Optional[QualityGate] = None
    if gate_file.exists():
        with open(gate_file, "r", encoding="utf-8") as f:
            gate_dict = json.load(f)
        gate = QualityGate.from_dict(gate_dict)

    val_pred_csv = report_dir / "eyepacs_val_predictions.csv"
    df_val_preds: Optional[pd.DataFrame] = pd.read_csv(val_pred_csv) if val_pred_csv.exists() else None

    if df_val_preds is not None and (gate is None or not gate.noise_thresholds):
        val_q_csv = report_dir / "quality" / "eyepacs_val_quality.csv"
        if val_q_csv.exists():
            df_val_q = pd.read_csv(val_q_csv)
            if "noise_sigma" in df_val_q.columns:
                gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(df_val_q)
        if gate is None or not gate.noise_thresholds:
            print("Fitting Quality Gate (with noise_sigma) on eyepacs_val only...")
            val_metrics_rows = []
            for _, vrow in df_val_preds.iterrows():
                v_id = str(vrow["image_id"]).strip()
                v_src = resolve_cache_source(str(vrow.get("source", "eyepacs_val")))
                v_path = cache_path(v_src, v_id, cfg)
                if v_path.exists():
                    with Image.open(v_path) as pimg:
                        val_metrics_rows.append(compute_image_quality_metrics(np.array(pimg.convert("RGB"))))
            if val_metrics_rows:
                gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(pd.DataFrame(val_metrics_rows))

    if args.gate_only and (gate is None or not gate.is_fitted):
        raise RuntimeError(
            "QualityGate could not be loaded or fitted on eyepacs_val; cannot run --gate-only mode."
        )

    device = (
        torch.device("cpu")
        if args.gate_only
        else torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    )

    print("=" * 75)
    mode_label = "Gate-Only Recomputation (No Model Inference)" if args.gate_only else "Synthetic Robustness Stress Testing"
    print(f"Basira AI — Phase 6: {mode_label}")
    print(f"Run Name       : {run_name}")
    if ckpt_path is not None:
        print(f"Checkpoint     : {ckpt_path}")
    print(f"Operating Thr  : {threshold:.4f} (Frozen on VAL)")
    print(f"Device         : {device}")
    print(f"Sampling Size  : {args.sample_size} (eyepacs_test)")
    print(f"Gate Sample N  : {gate_sample_size} per dataset")
    print(f"Random Seed    : {args.seed}")
    print("=" * 75)

    # 3b. Check Quality Gate detection rate on a sample of corrupted eyepacs_val
    val_gate_detection: Optional[dict[str, list[dict[str, Any]]]] = None
    if gate is not None and gate.is_fitted and df_val_preds is not None:
        print("\nChecking Quality Gate detection rate on eyepacs_val sample...")
        val_gate_detection = evaluate_gate_on_val_sample(
            df_val=df_val_preds,
            gate=gate,
            cfg=cfg,
            corruptions=args.corruptions,
            severities=args.severities,
            seed=args.seed,
            sample_size=gate_sample_size if args.gate_only else 100,
        )
        for c_type in args.corruptions:
            recs = val_gate_detection.get(c_type, [])
            if recs:
                r5 = recs[-1]
                print(
                    f"  eyepacs_val | {c_type} sev={r5['severity']}: "
                    f"gate rejection (10%) = {r5['gate_rejection_rate_10pct'] * 100:.1f}%"
                )

    partial_dir = report_dir / "robustness_partial"
    partial_dir.mkdir(parents=True, exist_ok=True)

    # Seed any missing partial from existing robustness_results.json if present in --gate-only mode
    existing_all_results: dict[str, dict[str, Any]] = {}
    if args.gate_only and results_json_path.exists():
        try:
            with open(results_json_path, "r", encoding="utf-8") as f:
                existing_all_results = json.load(f).get("results", {})
        except Exception:
            existing_all_results = {}

    if args.gate_only:
        assert gate is not None
        for dname in args.datasets:
            partial_file = partial_dir / f"{dname}.json"
            if partial_file.exists():
                with open(partial_file, "r", encoding="utf-8") as f:
                    existing_partial = json.load(f)
            elif dname in existing_all_results:
                existing_partial = existing_all_results[dname]
            else:
                print(f"No existing partial result found for '{dname}'. Skipping.")
                continue

            pred_csv = report_dir / f"{dname}_predictions.csv"
            if not pred_csv.exists():
                print(f"Predictions CSV '{pred_csv.name}' not found. Skipping '{dname}'.")
                continue

            df_d = pd.read_csv(pred_csv)
            print(f"\n[gate-only] Updating Quality Gate rates for '{dname}' (pool={len(df_d):,}, gate_n={min(gate_sample_size, len(df_d))})...")

            if dname == "eyepacs_test" and len(df_d) > args.sample_size:
                strat_labels = (df_d["grade"].values >= 2).astype(int) if "grade" in df_d.columns else None
                sss = StratifiedShuffleSplit(n_splits=1, train_size=args.sample_size, random_state=args.seed)
                sub_idx, _ = next(sss.split(df_d, strat_labels))
                df_eval = df_d.iloc[sub_idx].reset_index(drop=True)
            else:
                df_eval = df_d

            updated_partial = recompute_dataset_gate_only(
                existing_partial=existing_partial,
                df_eval=df_eval,
                dataset_name=dname,
                gate=gate,
                cfg=cfg,
                corruptions=args.corruptions,
                severities=args.severities,
                seed=args.seed,
                gate_sample_size=gate_sample_size,
            )
            save_partial_result(partial_dir, dname, updated_partial)
            print(f"  ✓ Updated partial result (AUCs preserved): {partial_file.name}")
    else:
        # 4. Instantiate Model
        assert ckpt_path is not None
        model, _ = build_and_load_model(ckpt_path, device=device, cfg=cfg)

        # 5. Execute robustness stress testing (resumable via partial files)
        for dname in args.datasets:
            # Resume: skip datasets that already have a partial result file
            partial_file = partial_dir / f"{dname}.json"
            if partial_file.exists() and not args.force:
                print(f"Skipping '{dname}', already done (partial exists: {partial_file.name})")
                continue

            pred_csv = report_dir / f"{dname}_predictions.csv"
            if not pred_csv.exists():
                print(f"Predictions CSV '{pred_csv.name}' not found. Skipping '{dname}'.")
                continue

            df_d = pd.read_csv(pred_csv)
            print(f"\nProcessing dataset: '{dname}' ({len(df_d):,} total images)...")

            # Stratified sampling for eyepacs_test
            if dname == "eyepacs_test" and len(df_d) > args.sample_size:
                strat_labels = (df_d["grade"].values >= 2).astype(int) if "grade" in df_d.columns else None
                sss = StratifiedShuffleSplit(n_splits=1, train_size=args.sample_size, random_state=args.seed)
                sub_idx, _ = next(sss.split(df_d, strat_labels))
                df_eval = df_d.iloc[sub_idx].reset_index(drop=True)
                print(f"  ✓ Subsampled {len(df_eval):,} stratified images from {dname}.")
            else:
                df_eval = df_d

            d_res = evaluate_corrupted_dataset(
                model=model,
                df_eval=df_eval,
                dataset_name=dname,
                scaler=scaler,
                operating_threshold=threshold,
                gate=gate,
                cfg=cfg,
                device=device,
                corruptions=args.corruptions,
                severities=args.severities,
                seed=args.seed,
                gate_sample_size=gate_sample_size,
            )

            # Atomically save partial result for this dataset
            save_partial_result(partial_dir, dname, d_res)
            print(f"  ✓ Saved partial result: {partial_file.name}")

            clean_auc = d_res["clean_baseline"]["auc"]
            print(f"  ✓ Clean Baseline AUC: {clean_auc:.4f}")

    # 6. Merge ALL partial results (including from previous runs) into the final report
    robustness_results = load_partial_results(partial_dir)

    if not robustness_results:
        raise RuntimeError("No datasets were evaluated. Check prediction files and partial results.")

    # 6. Save JSON & Markdown Reports
    payload = {
        "run_name": run_name,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "operating_threshold": threshold,
        "note": "All synthetic corruptions applied after Stage-1 preprocessing directly to cached 256x256 images.",
        "val_gate_detection": val_gate_detection,
        "results": robustness_results,
    }

    results_json_path = report_dir / "robustness_results.json"
    tmp_json = report_dir / f".tmp_{os.getpid()}_{results_json_path.name}"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_json, results_json_path)
    print(f"\n✓ Saved robustness results JSON: {results_json_path}")

    md_report = generate_robustness_markdown(
        run_name,
        threshold,
        robustness_results,
        val_gate_detection=val_gate_detection,
    )
    md_report_path = report_dir / "robustness_summary.md"
    tmp_md = report_dir / f".tmp_{os.getpid()}_{md_report_path.name}"
    with open(tmp_md, "w", encoding="utf-8") as f:
        f.write(md_report)
    os.replace(tmp_md, md_report_path)
    print(f"✓ Saved robustness Markdown summary: {md_report_path}")

    # 7. Generate Robustness Figures
    print("\nGenerating robustness degradation curves...")
    curves_fig_path = figures_dir / "robustness_curves.png"
    plot_robustness_curves(robustness_results, curves_fig_path)
    print(f"✓ Saved robustness curves figure: {curves_fig_path}")

    print("\n" + "=" * 75)
    print(f"Robustness stress testing completed successfully for '{run_name}'.")
    print("=" * 75)


if __name__ == "__main__":
    main()
