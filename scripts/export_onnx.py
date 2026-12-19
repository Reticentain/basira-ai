"""
scripts/export_onnx.py
======================
Phase 7: ONNX export, compression (FP32, FP16, static INT8 QDQ), parity check,
clinical evaluation, and app model card generation.

Outputs:
  - <checkpoints>/<run>/onnx/<run>_fp32.onnx
  - <checkpoints>/<run>/onnx/<run>_fp16.onnx
  - <checkpoints>/<run>/onnx/<run>_int8.onnx
  - reports/<run>/export_report.md
  - reports/<run>/export_results.json
  - reports/<run>/model_card.json

Runs cleanly in Colab on CPU. Reuses `scripts/export.py` and `basira.models.export`.

Usage:
    python scripts/export_onnx.py --run-name b0_referable_augrobust_s42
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
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.data.cache import compute_cache_tag, sync_image_cfg_from_cache_tag
from basira.data.dataset import CachedFundusDataset
from basira.data.loaders import read_split_csv
from basira.eval.calibration import PlattScaler
from basira.eval.inference import build_and_load_model, find_split_file, run_inference
from basira.eval.metrics import compute_auc, sensitivity_at_specificity
from basira.eval.quality import FeatureOODDetector, FundusFeatureProbe, QualityGate, RetinalImageCheck
from basira.models.backbone import resolve_timm_backbone_name
from basira.models.export import (
    convert_onnx_fp32_to_fp16,
    export_model_to_onnx,
    identify_sensitive_nodes_for_int8,
    quantize_onnx_dynamic_weights,
    quantize_onnx_static_qdq,
)
from scripts.export import resolve_checkpoint_and_size


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 7: Export ONNX (fp32, fp16, static int8 QDQ), verify parity, and write export_report.md + model_card.json.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="b0_referable_augrobust_s42",
        help="Run name whose checkpoint and reports are exported.",
    )
    parser.add_argument("--ckpt", type=str, default="best.pt", help="Checkpoint filename or path.")
    parser.add_argument("--model", type=str, default=None, help="Optional timm backbone override.")
    parser.add_argument("--input-size", type=int, default=None, help="Input size override.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument("--calib-n", type=int, default=200, help="Number of eyepacs_val images for QDQ calibration & parity.")
    parser.add_argument(
        "--test-sample-size",
        type=int,
        default=5000,
        help="Stratified sample size for eyepacs_test (same sample protocol as robustness.py).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for calibration and stratified test sampling.")
    parser.add_argument("--batch-size", type=int, default=64, help="CPU batch size for PyTorch/ONNX evaluation.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to store exported .onnx variants.")
    parser.add_argument("--report-dir", type=str, default=None, help="Report directory (default: cfg.output.reports/<run>).")
    parser.add_argument(
        "--int8-mode",
        type=str,
        default="auto",
        choices=["auto", "baseline", "percentile", "entropy", "exclude_sensitive", "qoperator", "dynamic", "all"],
        help="INT8 quantization strategy: 'auto' tries percentile -> entropy -> exclude_sensitive -> qoperator+dynamic and stops once AUC drop <= 0.02.",
    )
    parser.add_argument(
        "--refresh-card",
        action="store_true",
        help="Rewrite ONLY model_card.json from existing export_results.json and quality_analysis outputs without re-running ONNX exports or evaluation.",
    )
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides.")
    return parser.parse_args(argv)


def save_text_atomic(content: str, path: pathlib.Path) -> None:
    """Write text atomically using a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def _load_split_with_report_fallback(split_filename: str, pred_csv_path: pathlib.Path, cfg: Any) -> pd.DataFrame:
    """
    Prefer the run's saved predictions CSV (ensuring identical row order and stratified
    subsample as robustness.py), falling back to the canonical split CSV if absent.
    """
    if pred_csv_path.exists():
        return read_split_csv(pred_csv_path)
    return read_split_csv(find_split_file(split_filename, cfg))


def select_stratified_sample(
    df: pd.DataFrame,
    sample_size: int,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Deterministically select a stratified sample using the exact same protocol as robustness.py.
    """
    if len(df) <= sample_size:
        return df.reset_index(drop=True)
    if "grade" in df.columns:
        strat_labels = (df["grade"].values >= 2).astype(int)
        if len(np.unique(strat_labels)) >= 2:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=seed)
            sub_idx, _ = next(sss.split(df, strat_labels))
            return df.iloc[sub_idx].reset_index(drop=True)
    return df.sample(n=sample_size, random_state=seed).reset_index(drop=True)


def run_onnx_inference(
    onnx_path: str | pathlib.Path,
    loader: DataLoader,
) -> tuple[np.ndarray, Optional[tuple[int, ...]]]:
    """
    Execute ONNXRuntime inference on CPUExecutionProvider across a DataLoader.

    Returns (logits_1d, feature_sample_shape).
    """
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    all_logits: list[float] = []
    feat_shape: Optional[tuple[int, ...]] = None

    for batch in loader:
        images = batch[0]
        inp_np = images.numpy().astype(np.float32, copy=False)
        outputs = sess.run(None, {input_name: inp_np})
        logits_np = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
        all_logits.extend(logits_np.tolist())
        if feat_shape is None and len(outputs) >= 2:
            feat_shape = tuple(int(d) for d in np.asarray(outputs[1]).shape[1:])

    return np.asarray(all_logits, dtype=np.float64), feat_shape


def compute_variant_eval_metrics(
    labels: np.ndarray,
    logits: np.ndarray,
    scaler: PlattScaler,
    operating_threshold: float,
) -> dict[str, float]:
    """Compute AUC, sensitivity, and specificity at the frozen operating threshold."""
    y_true = np.asarray(labels, dtype=np.int64).ravel()
    probs = scaler.predict_proba(np.asarray(logits, dtype=np.float64).ravel())
    auc = float(compute_auc(y_true, probs))

    preds = (probs >= operating_threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (preds == 1)))
    fp = int(np.sum((y_true == 0) & (preds == 1)))
    tn = int(np.sum((y_true == 0) & (preds == 0)))
    fn = int(np.sum((y_true == 1) & (preds == 0)))

    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {"auc": auc, "sensitivity": sens, "specificity": spec}


def _is_int8_variant_name(name: str) -> bool:
    return name.lower().startswith("int8")


def _variant_passes_auc_drop(v_data: dict[str, Any], max_auc_drop: float = 0.02) -> bool:
    val_m = v_data.get("eyepacs_val") or {}
    tst_m = v_data.get("eyepacs_test_5k") or {}
    val_auc = val_m.get("auc")
    tst_auc = tst_m.get("auc")
    val_drop = val_m.get("auc_drop")
    tst_drop = tst_m.get("auc_drop")
    if val_auc is None or tst_auc is None or val_drop is None or tst_drop is None:
        return False
    if not (np.isfinite(val_auc) and np.isfinite(tst_auc) and np.isfinite(val_drop) and np.isfinite(tst_drop)):
        return False
    if float(val_drop) > max_auc_drop or float(tst_drop) > max_auc_drop:
        return False
    calib_drop = v_data.get("calib_200_auc_drop")
    if calib_drop is not None and (not np.isfinite(calib_drop) or float(calib_drop) > max_auc_drop):
        return False
    return True


def select_recommended_model(
    variant_results: dict[str, dict[str, Any]],
    max_auc_drop: float = 0.02,
    target_max_size_mb: float = 15.0,
    int8_attempts: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Select the recommended ONNX model for model_card.json:
      - Pick the best INT8 variant ONLY if it satisfies AUC drop <= max_auc_drop
        (and size <= target_max_size_mb when size is known).
      - Otherwise fall back to fp16 (or fp32 if fp16 is absent).
    """
    passing_int8: list[tuple[float, float, str, dict[str, Any]]] = []

    candidates: dict[str, dict[str, Any]] = {}
    for k, v in variant_results.items():
        if _is_int8_variant_name(k):
            candidates[k] = v
    if int8_attempts:
        for att in int8_attempts:
            k = str(att.get("variant", ""))
            if k and _is_int8_variant_name(k) and k not in candidates:
                candidates[k] = att

    for v_name, v_data in candidates.items():
        if not _variant_passes_auc_drop(v_data, max_auc_drop=max_auc_drop):
            continue
        size_mb = v_data.get("size_mb")
        if size_mb is not None and float(size_mb) > target_max_size_mb:
            continue
        val_drop = float(v_data["eyepacs_val"]["auc_drop"])
        tst_drop = float(v_data["eyepacs_test_5k"]["auc_drop"])
        score_drop = max(val_drop, tst_drop)
        sz_val = float(size_mb) if size_mb is not None else 9999.0
        passing_int8.append((score_drop, sz_val, v_name, v_data))

    if passing_int8:
        passing_int8.sort(key=lambda t: (t[0], t[1]))
        _, _, best_name, best_data = passing_int8[0]
        onnx_p = best_data.get("onnx_path") or ""
        fname = pathlib.Path(onnx_p).name if onnx_p else f"{best_name}.onnx"
        return {
            "variant": best_name,
            "file": fname,
            "path": onnx_p,
            "app_model_path": f"model/{fname}",
            "is_int8": True,
            "reason": f"INT8 variant '{best_name}' met AUC drop <= {max_auc_drop:.2f} on val and test-5k.",
        }

    # Fallback: fp16 (never recommend a broken int8)
    for fb in ("fp16", "fp32"):
        if fb in variant_results:
            fb_data = variant_results[fb]
            onnx_p = fb_data.get("onnx_path") or ""
            fname = pathlib.Path(onnx_p).name if onnx_p else f"{fb}.onnx"
            return {
                "variant": fb,
                "file": fname,
                "path": onnx_p,
                "app_model_path": f"model/{fname}",
                "is_int8": False,
                "reason": (
                    f"All INT8 variants failed AUC drop <= {max_auc_drop:.2f}; "
                    f"recommending {fb} ({fname}). Quantisation-aware fine-tuning (QAT) is out of scope."
                ),
            }

    return {
        "variant": None,
        "file": None,
        "path": None,
        "app_model_path": None,
        "is_int8": False,
        "reason": "No ONNX variant available.",
    }


def validate_recommended_model(
    recommended: dict[str, Any],
    variant_results: dict[str, dict[str, Any]],
    max_auc_drop: float = 0.02,
) -> None:
    """
    Safety guard: raise ValueError if an INT8 variant with AUC drop > max_auc_drop
    is marked as the recommended model.
    """
    rec_name = recommended.get("variant")
    if not rec_name or not _is_int8_variant_name(str(rec_name)):
        return
    v_data = variant_results.get(str(rec_name))
    if v_data is None:
        raise ValueError(f"Recommended INT8 variant '{rec_name}' not found in variant_results.")
    if not _variant_passes_auc_drop(v_data, max_auc_drop=max_auc_drop):
        val_drop = (v_data.get("eyepacs_val") or {}).get("auc_drop")
        tst_drop = (v_data.get("eyepacs_test_5k") or {}).get("auc_drop")
        raise ValueError(
            f"Refusing to recommend broken INT8 variant '{rec_name}': "
            f"val_drop={val_drop}, test_drop={tst_drop} exceeds max_auc_drop={max_auc_drop:.2f}."
        )


def load_quality_gate_and_retinal_check(
    report_dir: pathlib.Path,
    run_name: str,
) -> tuple[QualityGate, Optional[RetinalImageCheck], Optional[pd.DataFrame]]:
    """
    Load fitted QualityGate and RetinalImageCheck from reports/<run>/quality/.
    Fails loudly if QualityGate stats or 5% thresholds (including noise_sigma) are missing.
    """
    gate: Optional[QualityGate] = None
    retinal_check: Optional[RetinalImageCheck] = None
    quality_dir = report_dir / "quality"
    gate_file = quality_dir / "quality_gate.json"
    val_q_csv = quality_dir / "eyepacs_val_quality.csv"

    if gate_file.exists():
        with open(gate_file, "r", encoding="utf-8") as f:
            gate = QualityGate.from_dict(json.load(f))

    df_q: Optional[pd.DataFrame] = None
    if val_q_csv.exists():
        df_q = pd.read_csv(val_q_csv)

    if (gate is None or not gate.is_fitted or not gate.noise_thresholds) and df_q is not None and "noise_sigma" in df_q.columns:
        gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(df_q)

    if (
        gate is None
        or not gate.is_fitted
        or not gate.stats
        or gate.thresholds.get("reject_5%") is None
        or gate.noise_thresholds.get("reject_5%") is None
    ):
        raise RuntimeError(
            f"Missing fitted QualityGate stats or 5% thresholds (composite_score / noise_sigma) in '{quality_dir}'. "
            f"Run `python scripts/quality_analysis.py --run-name {run_name} --recompute` first, "
            f"then re-run `python scripts/export_onnx.py --run-name {run_name} --refresh-card`."
        )

    retinal_file = quality_dir / "retinal_check.json"
    if retinal_file.exists():
        with open(retinal_file, "r", encoding="utf-8") as f:
            retinal_check = RetinalImageCheck.from_dict(json.load(f))
    elif df_q is not None and {"retina_fill_fraction", "rg_ratio", "rb_ratio", "mean_brightness"}.issubset(df_q.columns):
        retinal_check = RetinalImageCheck().fit(df_q)

    return gate, retinal_check, df_q


def load_feature_ood_detector(report_dir: pathlib.Path) -> Optional[FeatureOODDetector]:
    """Load Stage-2 FeatureOODDetector from reports/<run>/quality/feature_ood.json if present."""
    ood_file = report_dir / "quality" / "feature_ood.json"
    if ood_file.exists():
        with open(ood_file, "r", encoding="utf-8") as f:
            return FeatureOODDetector.from_dict(json.load(f))
    return None


def load_feature_probe(report_dir: pathlib.Path) -> Optional[FundusFeatureProbe]:
    """Load supervised FundusFeatureProbe from reports/<run>/quality/feature_probe.json if present."""
    probe_file = report_dir / "quality" / "feature_probe.json"
    if probe_file.exists():
        with open(probe_file, "r", encoding="utf-8") as f:
            return FundusFeatureProbe.from_dict(json.load(f))
    return None


def build_model_card(
    run_name: str,
    backbone: str,
    cfg: Any,
    last_feature_layer: str,
    feature_shape: list[int],
    opset_version: int,
    variant_results: dict[str, dict[str, Any]],
    scaler: PlattScaler,
    operating_threshold: float,
    target_specificity: float,
    gate: Optional[QualityGate],
    retinal_check: Optional[RetinalImageCheck] = None,
    recommended: Optional[dict[str, Any]] = None,
    max_auc_drop: float = 0.02,
    df_q: Optional[pd.DataFrame] = None,
    feature_ood: Optional[FeatureOODDetector] = None,
    feature_probe: Optional[FundusFeatureProbe] = None,
) -> dict[str, Any]:
    """Build app-ready model_card.json payload."""
    if recommended is None:
        recommended = select_recommended_model(variant_results, max_auc_drop=max_auc_drop)
    validate_recommended_model(recommended, variant_results, max_auc_drop=max_auc_drop)

    if (
        gate is None
        or not gate.is_fitted
        or not gate.stats
        or gate.thresholds.get("reject_5%") is None
        or gate.noise_thresholds.get("reject_5%") is None
    ):
        raise RuntimeError(
            f"Refusing to write model_card.json with null QualityGate thresholds for '{run_name}'. "
            f"Run scripts/quality_analysis.py --run-name {run_name} first."
        )

    img_size = int(cfg.image.size)
    cache_tag = compute_cache_tag(cfg)

    thresh_5 = float(gate.thresholds["reject_5%"])
    noise_5 = float(gate.noise_thresholds["reject_5%"])
    st = {k: float(v) for k, v in gate.stats.items()}

    checks_5pct: dict[str, dict[str, Any]] = {
        "composite_score": {
            "threshold": thresh_5,
            "direction": "lower_bound",
            "reject_if": "composite_score < threshold",
        },
        "sharpness": {
            "z_reject_threshold": -1.0,
            "val_log_mean": st["sharp_mean"],
            "val_log_std": st["sharp_std"],
            "direction": "lower_bound",
            "reject_if": "log1p(sharpness) z-score < -1.0 (contributes to composite_score)",
        },
        "brightness": {
            "val_median": st["bright_median"],
            "val_std": st["bright_std"],
            "z_abs_deviation_threshold": 1.0,
            "direction": "two_sided",
            "reject_if": "|mean_brightness - val_median| / val_std > 1.0 (contributes to composite_score)",
        },
        "contrast": {
            "z_reject_threshold": -1.0,
            "val_mean": st["contrast_mean"],
            "val_std": st["contrast_std"],
            "direction": "lower_bound",
            "reject_if": "contrast z-score < -1.0 (contributes to composite_score)",
        },
        "fill_fraction": {
            "z_reject_threshold": -1.0,
            "val_mean": st["fill_mean"],
            "val_std": st["fill_std"],
            "direction": "lower_bound",
            "reject_if": "retina_fill_fraction z-score < -1.0 (contributes to composite_score)",
        },
        "noise_sigma": {
            "threshold": noise_5,
            "direction": "upper_bound",
            "reject_if": "noise_sigma > threshold",
        },
        "colour_cast": {
            "direction": "two_sided",
            "rg_min": float(retinal_check.bounds["rg_min"]) if (retinal_check and retinal_check.is_fitted) else None,
            "rg_max": float(retinal_check.bounds["rg_max"]) if (retinal_check and retinal_check.is_fitted) else None,
            "rb_min": float(retinal_check.bounds["rb_min"]) if (retinal_check and retinal_check.is_fitted) else None,
            "rb_max": float(retinal_check.bounds["rb_max"]) if (retinal_check and retinal_check.is_fitted) else None,
            "reject_if": "rg_ratio or rb_ratio outside eyepacs_val [0.5%, 99.5%] bounds",
        },
    }

    if df_q is not None:
        if "sharpness" in df_q.columns:
            checks_5pct["sharpness"]["p5"] = float(np.percentile(df_q["sharpness"].values, 5.0))
        if "mean_brightness" in df_q.columns:
            checks_5pct["brightness"]["p5"] = float(np.percentile(df_q["mean_brightness"].values, 5.0))
            checks_5pct["brightness"]["p95"] = float(np.percentile(df_q["mean_brightness"].values, 95.0))
        if "contrast" in df_q.columns:
            checks_5pct["contrast"]["p5"] = float(np.percentile(df_q["contrast"].values, 5.0))
        if "retina_fill_fraction" in df_q.columns:
            checks_5pct["fill_fraction"]["p5"] = float(np.percentile(df_q["retina_fill_fraction"].values, 5.0))

    gate_section: dict[str, Any] = {
        "tier": "reject_5%",
        "fitted_on": "eyepacs_val",
        "composite_score_threshold": thresh_5,
        "noise_sigma_threshold": noise_5,
        "stats": st,
        "checks": checks_5pct,
        "composite_weights": {
            "log_sharpness_z": 1.0,
            "contrast_z": 1.2,
            "retina_fill_fraction_z": 0.8,
            "brightness_abs_deviation_z": -1.0,
        },
        "rule": "Reject if composite_score < composite_score_threshold or noise_sigma > noise_sigma_threshold",
    }

    retinal_section: dict[str, Any]
    if retinal_check is not None and retinal_check.is_fitted:
        retinal_section = {
            "fitted_on": "eyepacs_val",
            "is_fitted": True,
            "bounds": {k: float(v) for k, v in retinal_check.bounds.items()},
            "message": "Not a retinal image",
        }
    else:
        retinal_section = {
            "fitted_on": "eyepacs_val",
            "is_fitted": False,
            "bounds": {},
            "message": "Not a retinal image",
        }
    if feature_ood is not None and feature_ood.is_fitted:
        retinal_section["feature_ood"] = feature_ood.to_dict()
    else:
        retinal_section["feature_ood"] = {"is_fitted": False, "message": "Not a retinal image"}

    if feature_probe is not None and feature_probe.is_fitted:
        feature_probe_section = feature_probe.to_dict()
    else:
        feature_probe_section = {"is_fitted": False, "message": "Not a retinal image"}

    clahe_on = bool(cfg.image.apply_clahe)
    clahe_clip = float(cfg.image.clahe_clip_limit)
    clahe_grid = [int(x) for x in cfg.image.clahe_tile_grid]

    prep_desc = (
        f"Stage 1: Detect circular fundus mask (grayscale -> blur -> threshold tol=10 -> morph open -> largest CC), "
        f"crop bounding box, symmetrically pad to square with 0, resize to {img_size}x{img_size} "
        f"(INTER_AREA when downsampling, INTER_LINEAR when upsampling), "
        + (
            f"apply CLAHE (clip_limit={clahe_clip:.1f}, tile_grid={clahe_grid[0]}x{clahe_grid[1]}) on LAB L-channel only, "
            if clahe_on
            else "skip CLAHE enhancement, "
        )
        + "and zero all background pixels outside the retina mask. "
        + f"Stage 2: Convert RGB uint8 [0, 255] to float32 [0.0, 1.0] (NCHW) and normalize with "
        + f"mean={list(cfg.image.mean)}, std={list(cfg.image.std)}."
    )

    artifacts = {
        v_name: {
            "path": v_data.get("onnx_path"),
            "size_mb": v_data.get("size_mb"),
            "max_abs_logit_diff": v_data.get("max_abs_logit_diff"),
            "eyepacs_val": v_data.get("eyepacs_val"),
            "eyepacs_test_5k": v_data.get("eyepacs_test_5k"),
        }
        for v_name, v_data in variant_results.items()
        if v_name != "pytorch_fp32"
    }

    return {
        "run_name": run_name,
        "model": {
            "backbone": backbone,
            "task": "referable",
            "num_classes": 1,
            "onnx_opset": int(opset_version),
            "outputs": ["logit", "last_features"],
            "last_feature_layer": last_feature_layer,
            "feature_shape": feature_shape,
            "recommended_variant": recommended.get("variant"),
            "recommended_file": recommended.get("file"),
            "app_model_path": recommended.get("app_model_path"),
            "recommendation_reason": recommended.get("reason"),
            "artifacts": artifacts,
        },
        "recommended_model": recommended,
        "input": {
            "size": img_size,
            "height": img_size,
            "width": img_size,
            "channels": int(cfg.image.channels),
            "color_space": "RGB",
            "layout": "NCHW",
            "mean": [float(x) for x in cfg.image.mean],
            "std": [float(x) for x in cfg.image.std],
        },
        "calibration": {
            "method": "platt_scaling",
            "slope": float(scaler.slope),
            "intercept": float(scaler.intercept),
            "operating_threshold": float(operating_threshold),
            "target_specificity": float(target_specificity),
            "fitted_on": "eyepacs_val",
        },
        "quality_gate": gate_section,
        "retinal_check_mode": str(
            getattr(getattr(cfg, "evaluation", None), "retinal_check_mode", "warn") or "warn"
        ),
        "retinal_check": retinal_section,
        "feature_probe": feature_probe_section,
        "preprocessing": {
            "cache_tag": cache_tag,
            "apply_border_crop": bool(cfg.image.apply_border_crop),
            "border_crop_tol": 10,
            "pad_to_square": True,
            "apply_clahe": clahe_on,
            "clahe_color_space": "LAB_L_ONLY",
            "clahe_clip_limit": clahe_clip,
            "clahe_tile_grid": clahe_grid,
            "background_zeroed": True,
            "description": prep_desc,
        },
    }


def generate_export_report_markdown(payload: dict[str, Any]) -> str:
    """Build export_report.md summarizing compression, parity, and clinical accuracy."""
    run_name = payload["run_name"]
    backbone = payload["backbone"]
    thresh = payload["operating_threshold"]
    max_mb = payload["targets"]["target_max_size_mb"]
    max_drop = payload["targets"]["target_max_auc_drop"]
    calib_n = payload["calib_n"]
    test_n = payload["test_sample_n"]
    variants = payload["variants"]

    lines = [
        f"# Basira AI — Phase 7: ONNX Export & Compression Report (`{run_name}`)",
        "",
        f"- **Backbone:** `{backbone}`  |  **Opset:** `{payload['opset_version']}`  |  **Input:** `{payload['input_size']}x{payload['input_size']}`",
        f"- **Outputs:** `logit` (1D per sample) and `last_features` (`{payload['last_feature_layer']}`, spatial `{payload['feature_shape']}`)",
        f"- **Operating Threshold:** `{thresh:.4f}` (Platt calibrated, frozen on `eyepacs_val`)",
        f"- **Parity & Calibration Sample:** `{calib_n}` `eyepacs_val` images  |  **Test Sample:** `{test_n:,}` stratified `eyepacs_test` images",
        f"- **Compression Targets:** Size <= `{max_mb:.1f} MB`, AUC Drop <= `{max_drop:.2f}`",
        "",
        "| Variant | Size (MB) | Size Target | Max |Δ Logit| (200 Val) | Val AUC | Val AUC Drop | Val Sens@Thr | Val Spec@Thr | Test (5k) AUC | Test AUC Drop | Test Sens@Thr | Test Spec@Thr | Targets Met |",
        "|:---|---:|:---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for v_name in list(variants.keys()):
        if v_name not in ("pytorch_fp32", "fp32", "fp16") and not _is_int8_variant_name(v_name):
            continue
        v = variants[v_name]
        val_m = v["eyepacs_val"]
        tst_m = v["eyepacs_test_5k"]
        sz = f"{v['size_mb']:.2f}" if v.get("size_mb") is not None else "—"
        sz_ok = "PASS" if v.get("size_target_met") else ("—" if v_name == "pytorch_fp32" else "FAIL")
        diff_str = f"{v['max_abs_logit_diff']:.6f}" if v.get("max_abs_logit_diff") is not None else "0.000000"
        val_drop = val_m.get("auc_drop", 0.0)
        tst_drop = tst_m.get("auc_drop", 0.0)
        all_ok = "PASS" if v.get("all_targets_met") else ("REF" if v_name == "pytorch_fp32" else "FAIL")
        rec_tag = " **[RECOMMENDED]**" if payload.get("recommended_model", {}).get("variant") == v_name else ""

        lines.append(
            f"| `{v_name}`{rec_tag} | `{sz}` | {sz_ok} | `{diff_str}` | "
            f"`{val_m['auc']:.4f}` | `{val_drop:+.4f}` | `{val_m['sensitivity']:.4f}` | `{val_m['specificity']:.4f}` | "
            f"`{tst_m['auc']:.4f}` | `{tst_drop:+.4f}` | `{tst_m['sensitivity']:.4f}` | `{tst_m['specificity']:.4f}` | **{all_ok}** |"
        )

    int8_attempts = payload.get("int8_attempts") or []
    if int8_attempts:
        rec_var = payload.get("recommended_model", {}).get("variant")
        lines.extend([
            "",
            "### INT8 Quantization Attempts",
            "",
            "| Attempt | Method / Format | Calib N | Size (MB) | Calib (200) AUC | Val AUC | Val Drop | Test (5k) AUC | Test Drop | Max |Δ Logit| | Status |",
            "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for att in int8_attempts:
            v_name = att["variant"]
            mark = " **[RECOMMENDED]**" if rec_var == v_name else ""
            val_m = att.get("eyepacs_val") or {}
            tst_m = att.get("eyepacs_test_5k") or {}
            c_auc = att.get("calib_200_auc")
            c_auc_s = f"`{c_auc:.4f}`" if c_auc is not None else "—"
            v_auc_s = f"`{val_m['auc']:.4f}`" if val_m.get("auc") is not None else "—"
            v_drop_s = f"`{val_m['auc_drop']:+.4f}`" if val_m.get("auc_drop") is not None else "—"
            t_auc_s = f"`{tst_m['auc']:.4f}`" if tst_m.get("auc") is not None else "—"
            t_drop_s = f"`{tst_m['auc_drop']:+.4f}`" if tst_m.get("auc_drop") is not None else "—"
            sz_s = f"`{att['size_mb']:.2f}`" if att.get("size_mb") is not None else "—"
            diff_s = f"`{att['max_abs_logit_diff']:.6f}`" if att.get("max_abs_logit_diff") is not None else "—"
            status = "**PASS**" if att.get("passed") else "**FAIL**"
            lines.append(
                f"| `{v_name}`{mark} | `{att.get('method_label', '')}` | `{att.get('calib_n', '—')}` | "
                f"{sz_s} | {c_auc_s} | {v_auc_s} | {v_drop_s} | {t_auc_s} | {t_drop_s} | {diff_s} | {status} |"
            )

        for att in int8_attempts:
            if att.get("n_nodes_excluded"):
                excl = att.get("nodes_excluded") or []
                lines.append("")
                lines.append(
                    f"- **`{att['variant']}` excluded nodes ({att['n_nodes_excluded']}):** "
                    + ", ".join(f"`{n}`" for n in excl[:25])
                    + (" ..." if len(excl) > 25 else "")
                )

    rec = payload.get("recommended_model") or {}
    lines.extend([
        "",
        f"### Recommended Model for App (`model_card.json`)",
        f"- **Selected Variant:** `{rec.get('variant')}` (`{rec.get('file')}`)",
        f"- **Reason:** {rec.get('reason', '—')}",
        "",
        "### Notes",
        "- `fp16`: IEEE-754 float16 weights validated on ONNXRuntime `CPUExecutionProvider`.",
        f"- Static INT8 attempts calibrated on un-augmented `eyepacs_val` images (max allowed AUC drop: `{max_drop:.2f}`; QAT is out of scope).",
        "- All sensitivity and specificity numbers use the frozen `eyepacs_val` Platt scaler and operating threshold.",
    ])
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.set:
        apply_overrides(cfg, args.set)
    sync_image_cfg_from_cache_tag(cfg)

    run_name = args.run_name.strip()
    report_dir = pathlib.Path(args.report_dir) if args.report_dir else pathlib.Path(cfg.output.reports) / run_name
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibration & Quality Gate (frozen on eyepacs_val ONLY; fail loudly if missing)
    calib_file = report_dir / "calibration.json"
    if not calib_file.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {calib_file}. Please run scripts/evaluate.py first."
        )
    with open(calib_file, "r", encoding="utf-8") as f:
        calib_data = json.load(f)
    threshold = float(calib_data["operating_threshold"])
    scaler = PlattScaler(slope=float(calib_data["slope"]), intercept=float(calib_data["intercept"]))
    scaler.is_fitted = True

    gate, retinal_check, df_q = load_quality_gate_and_retinal_check(report_dir, run_name=run_name)
    feature_ood = load_feature_ood_detector(report_dir)
    feature_probe = load_feature_probe(report_dir)

    if args.refresh_card:
        export_res_file = report_dir / "export_results.json"
        if not export_res_file.exists():
            raise FileNotFoundError(
                f"export_results.json not found at {export_res_file}; run full export_onnx.py first."
            )
        with open(export_res_file, "r", encoding="utf-8") as f:
            export_payload = json.load(f)
        if export_payload.get("input_size"):
            cfg.image.size = int(export_payload["input_size"])
        variant_results = export_payload["variants"]
        target_max_drop = float(
            export_payload.get("targets", {}).get("target_max_auc_drop", cfg.compression.target_max_auc_drop)
        )
        recommended = select_recommended_model(
            variant_results=variant_results,
            max_auc_drop=target_max_drop,
            target_max_size_mb=float(
                export_payload.get("targets", {}).get("target_max_size_mb", cfg.compression.target_max_size_mb)
            ),
            int8_attempts=export_payload.get("int8_attempts"),
        )
        model_card = build_model_card(
            run_name=run_name,
            backbone=export_payload["backbone"],
            cfg=cfg,
            last_feature_layer=export_payload["last_feature_layer"],
            feature_shape=export_payload["feature_shape"],
            opset_version=int(export_payload.get("opset_version", args.opset)),
            variant_results=variant_results,
            scaler=scaler,
            operating_threshold=threshold,
            target_specificity=float(calib_data.get("target_specificity", cfg.evaluation.target_specificity)),
            gate=gate,
            retinal_check=retinal_check,
            recommended=recommended,
            max_auc_drop=target_max_drop,
            df_q=df_q,
            feature_ood=feature_ood,
            feature_probe=feature_probe,
        )
        save_text_atomic(json.dumps(model_card, indent=2), report_dir / "model_card.json")
        print(f"✓ Refreshed model card : {report_dir / 'model_card.json'}")
        return

    ckpt_path, ckpt_meta, img_size = resolve_checkpoint_and_size(
        run_name=run_name,
        ckpt_arg_str=args.ckpt,
        cfg=cfg,
        input_size_override=args.input_size,
    )

    device = torch.device("cpu")
    model, ckpt_meta = build_and_load_model(
        ckpt_path, device=device, backbone_override=args.model, cfg=cfg
    )
    backbone = resolve_timm_backbone_name(
        args.model
        or ckpt_meta.get("model")
        or ckpt_meta.get("ablation", {}).get("backbone")
        or ckpt_meta.get("config", {}).get("model", {}).get("backbone")
        or cfg.model.backbone
    )

    onnx_dir = pathlib.Path(args.output_dir) if args.output_dir else pathlib.Path(cfg.output.checkpoints) / run_name / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    # 2. Validation, Calibration (200), and Stratified Test (5000) Datasets
    df_val = _load_split_with_report_fallback("eyepacs_val.csv", report_dir / "eyepacs_val_predictions.csv", cfg)
    df_calib = select_stratified_sample(df_val, sample_size=args.calib_n, seed=args.seed)
    df_test_full = _load_split_with_report_fallback("eyepacs_test.csv", report_dir / "eyepacs_test_predictions.csv", cfg)
    df_test_5k = select_stratified_sample(df_test_full, sample_size=args.test_sample_size, seed=args.seed)

    calib_ds = CachedFundusDataset(df_calib, cfg=cfg, train=False, task="referable", check_files=True)
    val_ds = CachedFundusDataset(df_val, cfg=cfg, train=False, task="referable", check_files=True)
    test_ds = CachedFundusDataset(df_test_5k, cfg=cfg, train=False, task="referable", check_files=True)

    calib_loader = DataLoader(calib_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    y_calib = (df_calib["grade"].values >= 2).astype(np.int64)
    y_val = (df_val["grade"].values >= 2).astype(np.int64)
    y_test = (df_test_5k["grade"].values >= 2).astype(np.int64)

    # 3. Export ONNX Variants (FP32, FP16)
    print("=" * 75)
    print(f"Basira AI — Phase 7: ONNX Export & Compression ({run_name})")
    print(f"Backbone : {backbone} | Input: {img_size}x{img_size} | Opset: {args.opset} | INT8 mode: {args.int8_mode}")
    print(f"Val N    : {len(df_val):,} (Calib/Parity N={len(df_calib)}) | Test Sample N={len(df_test_5k):,}")
    print("=" * 75)

    fp32_path = onnx_dir / f"{run_name}_fp32.onnx"
    fp16_path = onnx_dir / f"{run_name}_fp16.onnx"

    fp32_meta = export_model_to_onnx(
        model=model,
        output_path=fp32_path,
        input_size=(img_size, img_size),
        opset_version=args.opset,
        include_features=True,
        logit_output_name="logit",
        feature_output_name="last_features",
    )
    print(f"✓ Exported FP32     : {fp32_path} ({fp32_meta['actual_onnx_size_mb']:.2f} MB)")

    fp16_meta = convert_onnx_fp32_to_fp16(fp32_path, fp16_path, input_size=(img_size, img_size))
    print(f"✓ Exported FP16     : {fp16_path} ({fp16_meta['actual_onnx_size_mb']:.2f} MB, mode={fp16_meta['fp16_mode']})")

    # 4. PyTorch Baseline & Parity + Clinical Evaluation
    pt_calib_logits, _ = run_inference(model, calib_loader, device)
    pt_val_logits, _ = run_inference(model, val_loader, device)
    pt_test_logits, _ = run_inference(model, test_loader, device)

    pt_calib_auc = float(compute_auc(y_calib, scaler.predict_proba(pt_calib_logits)))
    pt_val_metrics = compute_variant_eval_metrics(y_val, pt_val_logits, scaler, threshold)
    pt_test_metrics = compute_variant_eval_metrics(y_test, pt_test_logits, scaler, threshold)
    pt_val_metrics["auc_drop"] = 0.0
    pt_test_metrics["auc_drop"] = 0.0

    target_max_mb = float(cfg.compression.target_max_size_mb)
    target_max_drop = float(cfg.compression.target_max_auc_drop)

    variant_results: dict[str, dict[str, Any]] = {
        "pytorch_fp32": {
            "size_mb": None,
            "max_abs_logit_diff": 0.0,
            "size_target_met": None,
            "all_targets_met": True,
            "eyepacs_val": pt_val_metrics,
            "eyepacs_test_5k": pt_test_metrics,
        }
    }

    def _eval_onnx_variant(v_name: str, v_path: pathlib.Path, v_meta: dict[str, Any]) -> dict[str, Any]:
        onnx_calib_logits, feat_shape = run_onnx_inference(v_path, calib_loader)
        max_abs_diff = float(np.max(np.abs(onnx_calib_logits - pt_calib_logits)))
        mean_abs_diff = float(np.mean(np.abs(onnx_calib_logits - pt_calib_logits)))
        calib_auc = float(compute_auc(y_calib, scaler.predict_proba(onnx_calib_logits)))
        calib_auc_drop = float(pt_calib_auc - calib_auc)

        onnx_val_logits, _ = run_onnx_inference(v_path, val_loader)
        onnx_test_logits, _ = run_onnx_inference(v_path, test_loader)

        v_val_m = compute_variant_eval_metrics(y_val, onnx_val_logits, scaler, threshold)
        v_test_m = compute_variant_eval_metrics(y_test, onnx_test_logits, scaler, threshold)
        v_val_m["auc_drop"] = float(pt_val_metrics["auc"] - v_val_m["auc"])
        v_test_m["auc_drop"] = float(pt_test_metrics["auc"] - v_test_m["auc"])

        size_mb = float(v_meta["actual_onnx_size_mb"])
        size_ok = bool(size_mb <= target_max_mb)
        drop_ok = bool(v_val_m["auc_drop"] <= target_max_drop and v_test_m["auc_drop"] <= target_max_drop)

        rec = {
            "onnx_path": str(v_path),
            "size_mb": size_mb,
            "size_bytes": int(v_meta["actual_onnx_size_bytes"]),
            "max_abs_logit_diff": max_abs_diff,
            "mean_abs_logit_diff": mean_abs_diff,
            "calib_200_auc": calib_auc,
            "calib_200_auc_drop": calib_auc_drop,
            "feature_shape": list(feat_shape) if feat_shape else None,
            "size_target_met": size_ok,
            "auc_drop_target_met": drop_ok,
            "all_targets_met": bool(size_ok and drop_ok),
            "eyepacs_val": v_val_m,
            "eyepacs_test_5k": v_test_m,
        }
        print(
            f"  [{v_name}] {size_mb:.2f} MB | max|Δlogit|={max_abs_diff:.5f} | "
            f"calib200_AUC={calib_auc:.4f} (drop={calib_auc_drop:+.4f}) | "
            f"val_AUC={v_val_m['auc']:.4f} (drop={v_val_m['auc_drop']:+.4f}) | "
            f"test5k_AUC={v_test_m['auc']:.4f} (drop={v_test_m['auc_drop']:+.4f})"
        )
        return rec

    for v_name, v_path, v_meta in [
        ("fp32", fp32_path, fp32_meta),
        ("fp16", fp16_path, fp16_meta),
    ]:
        variant_results[v_name] = _eval_onnx_variant(v_name, v_path, v_meta)

    # 5. INT8 Quantization Strategy & Ordered Fallback (--int8-mode)
    calib_200_tensors = [calib_ds[i][0].numpy() for i in range(len(calib_ds))]
    calib_500_n = min(len(df_val), max(len(df_calib), 500))
    df_calib_500 = select_stratified_sample(df_val, sample_size=calib_500_n, seed=args.seed)
    calib_500_ds = CachedFundusDataset(df_calib_500, cfg=cfg, train=False, task="referable", check_files=True)
    calib_500_tensors = [calib_500_ds[i][0].numpy() for i in range(len(calib_500_ds))]

    mode = args.int8_mode.strip().lower()
    if mode == "auto":
        plan = ["percentile", "entropy", "exclude_sensitive", "qoperator", "dynamic"]
    elif mode == "all":
        plan = ["baseline", "percentile", "entropy", "exclude_sensitive", "qoperator", "dynamic"]
    else:
        plan = [mode]

    int8_attempts: list[dict[str, Any]] = []
    sensitive_nodes_cache: Optional[list[str]] = None
    stopped_early = False

    for step in plan:
        if stopped_early:
            break

        if step == "baseline":
            v_key = "int8_qdq"
            out_p = onnx_dir / f"{run_name}_int8.onnx"
            method_label = "QDQ / MinMax / per_channel=True"
            c_n = len(calib_200_tensors)
            meta = quantize_onnx_static_qdq(
                fp32_path=fp32_path,
                int8_path=out_p,
                calibration_samples=calib_200_tensors,
                input_name="input",
            )
        elif step == "percentile":
            v_key = "int8_percentile"
            out_p = onnx_dir / f"{run_name}_int8_percentile.onnx"
            method_label = "QDQ / Percentile(99.99) / per_channel=True"
            c_n = len(calib_500_tensors)
            meta = quantize_onnx_static_qdq(
                fp32_path=fp32_path,
                int8_path=out_p,
                calibration_samples=calib_500_tensors,
                input_name="input",
                per_channel=True,
                calibrate_method="Percentile",
                percentile=99.99,
            )
        elif step == "entropy":
            v_key = "int8_entropy"
            out_p = onnx_dir / f"{run_name}_int8_entropy.onnx"
            method_label = "QDQ / Entropy / per_channel=True"
            c_n = len(calib_500_tensors)
            meta = quantize_onnx_static_qdq(
                fp32_path=fp32_path,
                int8_path=out_p,
                calibration_samples=calib_500_tensors,
                input_name="input",
                per_channel=True,
                calibrate_method="Entropy",
            )
        elif step == "exclude_sensitive":
            v_key = "int8_exclude_sensitive"
            out_p = onnx_dir / f"{run_name}_int8_exclude_sensitive.onnx"
            method_label = "QDQ / Percentile(99.99) / exclude SE+stem+head"
            c_n = len(calib_500_tensors)
            if sensitive_nodes_cache is None:
                sensitive_nodes_cache = identify_sensitive_nodes_for_int8(fp32_path)
            meta = quantize_onnx_static_qdq(
                fp32_path=fp32_path,
                int8_path=out_p,
                calibration_samples=calib_500_tensors,
                input_name="input",
                per_channel=True,
                calibrate_method="Percentile",
                percentile=99.99,
                nodes_to_exclude=sensitive_nodes_cache,
            )
        elif step == "qoperator":
            v_key = "int8_qoperator"
            out_p = onnx_dir / f"{run_name}_int8_qoperator.onnx"
            method_label = "QOperator / Percentile(99.99) / per_channel=True"
            c_n = len(calib_500_tensors)
            meta = quantize_onnx_static_qdq(
                fp32_path=fp32_path,
                int8_path=out_p,
                calibration_samples=calib_500_tensors,
                input_name="input",
                per_channel=True,
                calibrate_method="Percentile",
                percentile=99.99,
                quant_format="QOperator",
            )
        elif step == "dynamic":
            v_key = "int8_dynamic"
            out_p = onnx_dir / f"{run_name}_int8_dynamic.onnx"
            method_label = "DynamicWeights (MatMul/Gemm/Conv)"
            c_n = 0
            meta = quantize_onnx_dynamic_weights(
                fp32_path=fp32_path,
                int8_path=out_p,
                input_size=(img_size, img_size),
            )
        else:
            continue

        rec = _eval_onnx_variant(v_key, out_p, meta)
        passed = _variant_passes_auc_drop(rec, max_auc_drop=target_max_drop)
        rec["method_label"] = method_label
        rec["calib_n"] = c_n
        rec["passed"] = passed
        rec["n_nodes_excluded"] = int(meta.get("n_nodes_excluded", 0))
        rec["nodes_excluded"] = list(meta.get("nodes_excluded", []))
        variant_results[v_key] = rec
        int8_attempts.append({"variant": v_key, **rec})

        # Stop early in 'auto' mode once drop <= 0.02 is confirmed on calib_200, val, and test_5k
        # (run dynamic alongside qoperator if step 4 was reached so comparison is always reported)
        if mode == "auto" and passed and step != "qoperator":
            stopped_early = True

    recommended = select_recommended_model(
        variant_results=variant_results,
        max_auc_drop=target_max_drop,
        target_max_size_mb=target_max_mb,
        int8_attempts=int8_attempts,
    )
    validate_recommended_model(recommended, variant_results, max_auc_drop=target_max_drop)
    print(f"\n★ Recommended model: {recommended.get('variant')} ({recommended.get('file')}) — {recommended.get('reason')}")

    # 6. Write export_results.json, export_report.md, and model_card.json atomically
    export_payload = {
        "run_name": run_name,
        "backbone": backbone,
        "checkpoint": str(ckpt_path),
        "opset_version": int(args.opset),
        "input_size": img_size,
        "last_feature_layer": fp32_meta["last_feature_layer"],
        "feature_shape": fp32_meta["feature_shape"],
        "operating_threshold": threshold,
        "calib_n": len(df_calib),
        "test_sample_n": len(df_test_5k),
        "seed": int(args.seed),
        "int8_mode": mode,
        "targets": {
            "target_max_size_mb": target_max_mb,
            "target_max_auc_drop": target_max_drop,
        },
        "recommended_model": recommended,
        "int8_attempts": int8_attempts,
        "variants": variant_results,
    }
    save_text_atomic(json.dumps(export_payload, indent=2), report_dir / "export_results.json")

    md = generate_export_report_markdown(export_payload)
    save_text_atomic(md, report_dir / "export_report.md")

    model_card = build_model_card(
        run_name=run_name,
        backbone=backbone,
        cfg=cfg,
        last_feature_layer=fp32_meta["last_feature_layer"],
        feature_shape=fp32_meta["feature_shape"],
        opset_version=args.opset,
        variant_results=variant_results,
        scaler=scaler,
        operating_threshold=threshold,
        target_specificity=float(calib_data.get("target_specificity", cfg.evaluation.target_specificity)),
        gate=gate,
        retinal_check=retinal_check,
        recommended=recommended,
        max_auc_drop=target_max_drop,
        df_q=df_q,
        feature_ood=feature_ood,
        feature_probe=feature_probe,
    )
    save_text_atomic(json.dumps(model_card, indent=2), report_dir / "model_card.json")

    print(f"\n✓ Saved export report : {report_dir / 'export_report.md'}")
    print(f"✓ Saved model card    : {report_dir / 'model_card.json'}")


if __name__ == "__main__":
    main()
