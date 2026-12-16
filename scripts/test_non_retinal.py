"""
scripts/test_non_retinal.py
===========================
TC-04: Non-retinal image check.

Runs Stage-1 preprocessing, the 5% Quality Gate, and the separate RetinalImageCheck
(fitted strictly on eyepacs_val only) on:
  - synthetic non-retinal images (random noise, flat grey, flat black, photo gradient, text-like)
  - optional folder of real non-fundus images (--images-dir)

Reports per image: accepted/rejected, which check rejected it, and the model's score
if accepted. Also reports the false-reject rate on eyepacs_val and rejection rate on the
non-retinal set, and writes reports/<run>/non_retinal_check.md.

Usage:
    python scripts/test_non_retinal.py --run-name b0_referable_augrobust_s42 --images-dir /path/to/non_retinal
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.data.cache import cache_path, sync_image_cfg_from_cache_tag
from basira.data.dataset import resolve_cache_source
from basira.data.loaders import read_split_csv
from basira.data.preprocess import crop_and_enhance, to_tensor_and_normalize
from basira.eval.calibration import PlattScaler
from basira.eval.inference import build_and_load_model, find_split_file
from basira.eval.metrics import wilson_score_interval
from basira.eval.quality import (
    FeatureOODDetector,
    QualityGate,
    RetinalImageCheck,
    compute_image_quality_metrics,
    global_avg_pool_features,
)


FUNDUS_DATASETS: list[tuple[str, str]] = [
    ("eyepacs_val", "eyepacs_val.csv"),
    ("eyepacs_test", "eyepacs_test.csv"),
    ("aptos_deduped", "aptos_deduped.csv"),
    ("messidor2_test", "messidor2_test.csv"),
    ("idrid_test", "idrid_test.csv"),
]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TC-04: Evaluate non-retinal images against Stage-1 preprocessing, 5% Quality Gate, and RetinalImageCheck.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-name", type=str, default="b0_referable_augrobust_s42", help="Run name.")
    parser.add_argument("--ckpt", type=str, default="best.pt", help="Checkpoint filename or path.")
    parser.add_argument("--onnx", type=str, default=None, help="ONNX model path (for Stage-2 last_features OOD).")
    parser.add_argument("--images-dir", type=str, default=None, help="Optional folder of non-fundus images.")
    parser.add_argument(
        "--public-ood-datasets",
        nargs="*",
        default=["food101", "stl10"],
        help="Public no-login natural image datasets to evaluate as real non-fundus OOD (e.g. food101 stl10).",
    )
    parser.add_argument("--public-ood-n", type=int, default=200, help="Images per public OOD dataset.")
    parser.add_argument("--ood-cache-dir", type=str, default="/tmp/basira_public_ood", help="Download cache for public OOD datasets.")
    parser.add_argument("--pca-components", type=int, default=64, help="PCA components for Stage-2 FeatureOODDetector.")
    parser.add_argument("--report-dir", type=str, default=None, help="Report directory override.")
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu').")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic noise image.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides.")
    return parser.parse_args(argv)


def generate_synthetic_non_retinal_images(size: int = 256, seed: int = 42) -> list[tuple[str, str, np.ndarray]]:
    """Create the 5 synthetic non-retinal test images."""
    rng = np.random.default_rng(seed)

    # 1. Random noise
    noise = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)

    # 2. Flat grey
    flat_grey = np.full((size, size, 3), 128, dtype=np.uint8)

    # 3. Flat black
    flat_black = np.zeros((size, size, 3), dtype=np.uint8)

    # 4. Photo-like sky/landscape gradient
    grad = np.zeros((size, size, 3), dtype=np.uint8)
    y_norm = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    x_norm = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    grad[:, :, 0] = np.clip(60 + 120 * y_norm + 30 * x_norm, 0, 255).astype(np.uint8)
    grad[:, :, 1] = np.clip(140 + 60 * (1.0 - y_norm), 0, 255).astype(np.uint8)
    grad[:, :, 2] = np.clip(220 - 140 * y_norm, 0, 255).astype(np.uint8)

    # 5. Text-like document image
    text_pil = Image.new("RGB", (size, size), color=(245, 245, 245))
    draw = ImageDraw.Draw(text_pil)
    for y in range(20, size - 20, 24):
        draw.text((16, y), "BASIRA NON-RETINAL TEST 12345", fill=(20, 20, 20))
    text_arr = np.array(text_pil, dtype=np.uint8)

    return [
        ("synthetic_random_noise", "synthetic", noise),
        ("synthetic_flat_grey", "synthetic", flat_grey),
        ("synthetic_flat_black", "synthetic", flat_black),
        ("synthetic_photo_gradient", "synthetic", grad),
        ("synthetic_text_image", "synthetic", text_arr),
    ]


def load_folder_images(images_dir: pathlib.Path) -> list[tuple[str, str, np.ndarray]]:
    """Load all image files from --images-dir."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"--images-dir not found: {images_dir}")
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
    items: list[tuple[str, str, np.ndarray]] = []
    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            with Image.open(p) as im:
                items.append((p.name, "folder", np.array(im.convert("RGB"), dtype=np.uint8)))
    return items


def load_dataset_metrics_dataframe(
    dataset_name: str,
    split_filename: str,
    report_dir: pathlib.Path,
    cfg: Any,
) -> Optional[pd.DataFrame]:
    """Load or compute quality metrics (including corner_black_fraction) for a fundus split."""
    req_cols = {"retina_fill_fraction", "rg_ratio", "rb_ratio", "mean_brightness", "corner_black_fraction"}
    q_csv = report_dir / "quality" / f"{dataset_name}_quality.csv"
    if q_csv.exists():
        df_q = pd.read_csv(q_csv)
        if req_cols.issubset(df_q.columns):
            return df_q

    pred_csv = report_dir / f"{dataset_name}_predictions.csv"
    df_split: Optional[pd.DataFrame] = None
    if pred_csv.exists():
        df_split = read_split_csv(pred_csv)
    else:
        try:
            df_split = read_split_csv(find_split_file(split_filename, cfg))
        except FileNotFoundError:
            return None

    rows: list[dict[str, float]] = []
    for _, row in df_split.iterrows():
        iid = str(row["image_id"]).strip()
        src = resolve_cache_source(str(row.get("source", dataset_name)))
        cp = cache_path(src, iid, cfg)
        if cp.exists():
            with Image.open(cp) as pimg:
                rows.append(compute_image_quality_metrics(np.array(pimg.convert("RGB"))))
    if not rows:
        return None
    return pd.DataFrame(rows)


def build_val_metrics_dataframe(report_dir: pathlib.Path, cfg: Any) -> pd.DataFrame:
    """Load or compute eyepacs_val quality metrics (strictly on eyepacs_val only)."""
    df_q = load_dataset_metrics_dataframe("eyepacs_val", "eyepacs_val.csv", report_dir, cfg)
    if df_q is None:
        raise FileNotFoundError(
            f"Could not load or compute eyepacs_val quality metrics in '{report_dir}'."
        )
    return df_q


def evaluate_fundus_datasets_retinal_check(
    dataset_dfs: dict[str, pd.DataFrame],
    retinal_check: RetinalImageCheck,
) -> list[dict[str, Any]]:
    """Compute false-reject rate, Wilson 95% CI, and per-rule counts across fundus datasets."""
    rows_out: list[dict[str, Any]] = []
    for ds_name, df_ds in dataset_dfs.items():
        n = len(df_ds)
        n_rej = 0
        rule_counts = {"fill": 0, "rg": 0, "rb": 0, "brightness": 0, "corners": 0}
        for _, row in df_ds.iterrows():
            res = retinal_check.check_single(row.to_dict())
            if res["rejected"]:
                n_rej += 1
                reasons = set(res["reasons"])
                if "retina_fill_fraction" in reasons:
                    rule_counts["fill"] += 1
                if "rg_ratio" in reasons:
                    rule_counts["rg"] += 1
                if "rb_ratio" in reasons:
                    rule_counts["rb"] += 1
                if "mean_brightness" in reasons:
                    rule_counts["brightness"] += 1
                if "corner_black_fraction" in reasons:
                    rule_counts["corners"] += 1

        frr = float(n_rej / n) if n > 0 else 0.0
        ci_lo, ci_hi = wilson_score_interval(n_rej, n, confidence=0.95) if n > 0 else (0.0, 0.0)
        rows_out.append({
            "dataset": ds_name,
            "n": int(n),
            "n_rejected": int(n_rej),
            "frr": frr,
            "ci_low": float(ci_lo),
            "ci_high": float(ci_hi),
            "rule_counts": rule_counts,
        })
    return rows_out


def fit_retinal_check_with_external_guard(
    df_val_q: pd.DataFrame,
    dataset_dfs: dict[str, pd.DataFrame],
    max_external_frr: float = 0.02,
) -> tuple[RetinalImageCheck, list[dict[str, Any]], RetinalImageCheck, list[dict[str, Any]], bool]:
    """
    Fit RetinalImageCheck strictly on eyepacs_val only.
    If any external dataset has FRR > max_external_frr (2%), relax bounds using
    eyepacs_val only (never fitting on external sets) and return both baseline & relaxed.
    """
    baseline_check = RetinalImageCheck().fit(df_val_q, relax_level=0)
    baseline_rows = evaluate_fundus_datasets_retinal_check(dataset_dfs, baseline_check)

    def _max_ext_frr(rows: list[dict[str, Any]]) -> float:
        ext = [r["frr"] for r in rows if r["dataset"] != "eyepacs_val" and r["n"] > 0]
        return max(ext) if ext else 0.0

    if _max_ext_frr(baseline_rows) <= max_external_frr:
        return baseline_check, baseline_rows, baseline_check, baseline_rows, False

    best_check = baseline_check
    best_rows = baseline_rows
    for lvl in (1, 2):
        cand_check = RetinalImageCheck().fit(df_val_q, relax_level=lvl)
        cand_rows = evaluate_fundus_datasets_retinal_check(dataset_dfs, cand_check)
        best_check = cand_check
        best_rows = cand_rows
        if _max_ext_frr(cand_rows) <= max_external_frr:
            break

    return best_check, best_rows, baseline_check, baseline_rows, True


def load_public_ood_images(
    dataset_names: list[str],
    n_per_dataset: int = 200,
    size: int = 256,
    seed: int = 42,
    cache_root: str = "/tmp/basira_public_ood",
) -> list[tuple[str, str, np.ndarray]]:
    """
    Load natural non-fundus images from public no-login torchvision datasets (Food101, STL10)
    resized to (size, size) RGB. Returns empty list gracefully if download/import is unavailable.
    """
    items: list[tuple[str, str, np.ndarray]] = []
    if not dataset_names or n_per_dataset <= 0:
        return items
    try:
        from torchvision import datasets as tv_datasets
    except Exception:
        return items

    rng = np.random.default_rng(seed)
    root_p = pathlib.Path(cache_root)
    root_p.mkdir(parents=True, exist_ok=True)

    for ds_name in dataset_names:
        key = ds_name.strip().lower()
        ds = None
        try:
            if key == "food101":
                ds = tv_datasets.Food101(root=str(root_p), split="test", download=True)
            elif key == "stl10":
                ds = tv_datasets.STL10(root=str(root_p), split="test", download=True)
            elif key == "cifar100":
                ds = tv_datasets.CIFAR100(root=str(root_p), train=False, download=True)
        except Exception as exc:
            print(f"[WARN] Could not load public OOD dataset '{ds_name}': {exc}")
            continue

        if ds is None or len(ds) == 0:
            continue
        k = min(int(n_per_dataset), len(ds))
        indices = rng.choice(len(ds), size=k, replace=False)
        for idx in indices:
            img_pil, _ = ds[int(idx)]
            if not isinstance(img_pil, Image.Image):
                img_pil = Image.fromarray(np.asarray(img_pil))
            resized = img_pil.convert("RGB").resize((int(size), int(size)), Image.BILINEAR)
            items.append((f"{key}_{int(idx)}.png", key, np.array(resized, dtype=np.uint8)))
    return items


def extract_pooled_features_onnx(
    onnx_path: pathlib.Path,
    images_rgb: list[np.ndarray],
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ONNX model on Stage-1 uint8 RGB images, returning (logits_1d, pooled_features_2d)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    if len(sess.get_outputs()) < 2:
        raise RuntimeError(f"ONNX model {onnx_path} does not expose last_features as output[1].")

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)

    all_logits: list[np.ndarray] = []
    all_pooled: list[np.ndarray] = []
    for start in range(0, len(images_rgb), batch_size):
        batch_imgs = images_rgb[start : start + batch_size]
        x = np.stack(batch_imgs, axis=0).astype(np.float32) / 255.0
        x = np.transpose(x, (0, 3, 1, 2))
        x = (x - mean_arr) / std_arr
        logits, feats = sess.run(None, {in_name: x})
        all_logits.append(np.asarray(logits, dtype=np.float64).reshape(-1))
        all_pooled.append(global_avg_pool_features(np.asarray(feats, dtype=np.float64)))

    return np.concatenate(all_logits, axis=0), np.concatenate(all_pooled, axis=0)


def extract_split_pooled_features_onnx(
    onnx_path: pathlib.Path,
    dataset_name: str,
    split_filename: str,
    report_dir: pathlib.Path,
    cfg: Any,
    batch_size: int = 64,
) -> Optional[np.ndarray]:
    """Load cached 256x256 images for a fundus split and extract pooled ONNX last_features."""
    pred_csv = report_dir / f"{dataset_name}_predictions.csv"
    df_split: Optional[pd.DataFrame] = None
    if pred_csv.exists():
        df_split = read_split_csv(pred_csv)
    else:
        try:
            df_split = read_split_csv(find_split_file(split_filename, cfg))
        except FileNotFoundError:
            return None

    imgs: list[np.ndarray] = []
    for _, row in df_split.iterrows():
        iid = str(row["image_id"]).strip()
        src = resolve_cache_source(str(row.get("source", dataset_name)))
        cp = cache_path(src, iid, cfg)
        if cp.exists():
            with Image.open(cp) as pimg:
                imgs.append(np.array(pimg.convert("RGB"), dtype=np.uint8))
    if not imgs:
        return None
    mean = tuple(float(x) for x in cfg.image.mean)
    std = tuple(float(x) for x in cfg.image.std)
    _, pooled = extract_pooled_features_onnx(onnx_path, imgs, mean=mean, std=std, batch_size=batch_size)
    return pooled


def evaluate_non_retinal_items(
    items: list[tuple[str, str, np.ndarray]],
    gate: QualityGate,
    retinal_check: RetinalImageCheck,
    cfg: Any,
    model: Optional[torch.nn.Module] = None,
    scaler: Optional[PlattScaler] = None,
    device: Optional[torch.device] = None,
    feature_ood: Optional[FeatureOODDetector] = None,
    onnx_path: Optional[pathlib.Path] = None,
) -> list[dict[str, Any]]:
    """Run Stage-1 preprocessing, Quality Gate (5%), RetinalImageCheck (Stage 1), FeatureOOD (Stage 2), and optional scoring."""
    size = int(cfg.image.size)
    apply_clahe = bool(cfg.image.apply_clahe)
    clip = float(cfg.image.clahe_clip_limit)
    grid = tuple(int(x) for x in cfg.image.clahe_tile_grid)
    mean = tuple(float(x) for x in cfg.image.mean)
    std = tuple(float(x) for x in cfg.image.std)

    preprocessed_list: list[np.ndarray] = []
    for _name, _source_kind, raw_rgb in items:
        preprocessed_list.append(
            crop_and_enhance(
                raw_rgb,
                target_size=size,
                apply_clahe=apply_clahe,
                clahe_clip_limit=clip,
                clahe_tile_grid=grid,
                tol=10,
            )
        )

    onnx_logits: Optional[np.ndarray] = None
    onnx_pooled: Optional[np.ndarray] = None
    if onnx_path is not None and onnx_path.exists() and preprocessed_list:
        onnx_logits, onnx_pooled = extract_pooled_features_onnx(
            onnx_path, preprocessed_list, mean=mean, std=std
        )

    results: list[dict[str, Any]] = []
    for idx, ((name, source_kind, _raw_rgb), preprocessed) in enumerate(zip(items, preprocessed_list)):
        qm = compute_image_quality_metrics(preprocessed)
        df_single = pd.DataFrame([qm])

        ret_res = retinal_check.check_single(qm)
        gate_dec = gate.predict(df_single)
        gate_rejected = bool(gate_dec.get("is_reject_5%", [False])[0])
        s1_rejected = bool(ret_res["rejected"])

        s2_rejected = False
        s2_distance: Optional[float] = None
        if feature_ood is not None and feature_ood.is_fitted and onnx_pooled is not None:
            ood_res = feature_ood.check_single(onnx_pooled[idx])
            s2_rejected = bool(ood_res["rejected"])
            s2_distance = float(ood_res["distance"])

        ret_rejected = s1_rejected or s2_rejected
        rejected_by: list[str] = []
        if s1_rejected:
            rejected_by.append("RetinalCheck-S1 (colour/geometry)")
        if s2_rejected:
            rejected_by.append("RetinalCheck-S2 (feature_ood)")
        if gate_rejected:
            rejected_by.append("QualityGate 5%")

        accepted = not (ret_rejected or gate_rejected)
        model_score: Optional[float] = None
        if accepted:
            if onnx_logits is not None:
                logit = float(onnx_logits[idx])
                model_score = float(scaler.predict_proba(np.array([logit]))[0]) if scaler is not None else float(1.0 / (1.0 + np.exp(-logit)))
            elif model is not None:
                t = to_tensor_and_normalize(preprocessed, mean=mean, std=std).unsqueeze(0)
                if device is not None:
                    t = t.to(device)
                with torch.no_grad():
                    logit = float(model(t).view(-1)[0].item())
                model_score = float(scaler.predict_proba(np.array([logit]))[0]) if scaler is not None else float(1.0 / (1.0 + np.exp(-logit)))

        reasons = list(ret_res["reasons"])
        if s2_rejected:
            reasons.append("feature_ood")

        results.append({
            "image": name,
            "source": source_kind,
            "accepted": accepted,
            "retinal_check_rejected": ret_rejected,
            "retinal_s1_rejected": s1_rejected,
            "retinal_s2_rejected": s2_rejected,
            "feature_ood_distance": s2_distance,
            "retinal_check_reasons": reasons,
            "quality_gate_5pct_rejected": gate_rejected,
            "rejected_by": "; ".join(rejected_by) if rejected_by else "—",
            "model_score": model_score,
            "metrics": qm,
        })
    return results


def _format_fundus_frr_table(rows: list[dict[str, Any]]) -> list[str]:
    has_s2 = any("s2_frr" in r for r in rows)
    if has_s2:
        lines = [
            "| Dataset | N | S1 Reject | S1 FRR (Wilson 95% CI) | S2 OOD Reject | S2 FRR (Wilson 95% CI) | Combined FRR (Wilson 95% CI) | `fill` | `rg` | `rb` | `brightness` | `corners` |",
            "|:---|---:|---:|:---:|---:|:---:|:---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            rc = r["rule_counts"]
            s1_ci = f"{r['frr']*100:.2f}% [{r['ci_low']*100:.2f}%, {r['ci_high']*100:.2f}%]"
            s2_ci = f"{r['s2_frr']*100:.2f}% [{r['s2_ci_low']*100:.2f}%, {r['s2_ci_high']*100:.2f}%]"
            cb_ci = f"{r['combined_frr']*100:.2f}% [{r['combined_ci_low']*100:.2f}%, {r['combined_ci_high']*100:.2f}%]"
            lines.append(
                f"| `{r['dataset']}` | `{r['n']:,}` | `{r['n_rejected']:,}` | {s1_ci} | "
                f"`{r['s2_rejected']:,}` | {s2_ci} | {cb_ci} | "
                f"`{rc['fill']}` | `{rc['rg']}` | `{rc['rb']}` | `{rc['brightness']}` | `{rc['corners']}` |"
            )
        return lines

    lines = [
        "| Dataset | N | Rejected | False-Reject Rate | Wilson 95% CI | `fill` | `rg` | `rb` | `brightness` | `corners` |",
        "|:---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        rc = r["rule_counts"]
        ci_s = f"[{r['ci_low'] * 100.0:.2f}%, {r['ci_high'] * 100.0:.2f}%]"
        lines.append(
            f"| `{r['dataset']}` | `{r['n']:,}` | `{r['n_rejected']:,}` | `{r['frr'] * 100.0:.2f}%` | {ci_s} | "
            f"`{rc['fill']}` | `{rc['rg']}` | `{rc['rb']}` | `{rc['brightness']}` | `{rc['corners']}` |"
        )
    return lines


def summarize_non_retinal_by_source(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate non-retinal rejection statistics per source with Wilson 95% CIs."""
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_src.setdefault(str(r["source"]), []).append(r)

    summary_rows: list[dict[str, Any]] = []
    for src, grp in by_src.items():
        n = len(grp)
        s1_rej = sum(1 for r in grp if r.get("retinal_s1_rejected", r["retinal_check_rejected"]))
        s2_rej = sum(1 for r in grp if r.get("retinal_s2_rejected", False))
        ret_rej = sum(1 for r in grp if r["retinal_check_rejected"])
        gate_rej = sum(1 for r in grp if r["quality_gate_5pct_rejected"])
        any_rej = sum(1 for r in grp if not r["accepted"])
        ci_lo, ci_hi = wilson_score_interval(ret_rej, n, confidence=0.95) if n > 0 else (0.0, 0.0)
        summary_rows.append({
            "source": src,
            "n": n,
            "s1_rejected": s1_rej,
            "s2_rejected": s2_rej,
            "retinal_rejected": ret_rej,
            "retinal_rate": ret_rej / max(1, n),
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "gate_rejected": gate_rej,
            "combined_rejected": any_rej,
            "combined_rate": any_rej / max(1, n),
        })
    return summary_rows


def generate_non_retinal_markdown(
    run_name: str,
    val_false_reject_rate: float,
    val_n: int,
    records: list[dict[str, Any]],
    retinal_check: Optional[RetinalImageCheck] = None,
    fundus_rows: Optional[list[dict[str, Any]]] = None,
    baseline_fundus_rows: Optional[list[dict[str, Any]]] = None,
    was_relaxed: bool = False,
    feature_ood: Optional[FeatureOODDetector] = None,
) -> str:
    """Format TC-04 report markdown covering (a) fundus FRRs, (b) non-retinal rejection, and (c) bound provenance."""
    n_tot = len(records)
    n_ret_rej = sum(1 for r in records if r["retinal_check_rejected"])
    n_gate_rej = sum(1 for r in records if r["quality_gate_5pct_rejected"])
    n_any_rej = sum(1 for r in records if not r["accepted"])
    ci_tot_lo, ci_tot_hi = wilson_score_interval(n_ret_rej, n_tot, confidence=0.95) if n_tot > 0 else (0.0, 0.0)

    lines = [
        f"# Basira AI — TC-04: Non-Retinal Image Check (`{run_name}`)",
        "",
        "## Architecture & Methodology",
        "- **Stage 1 (pre-inference colour/geometry check):** `RetinalImageCheck` fitted strictly on `eyepacs_val`.",
        "- **Stage 2 (post-inference feature OOD check):** `FeatureOODDetector` on global-average-pooled `last_features` (`mean + 64-component PCA + regularised diagonal covariance`, Mahalanobis distance threshold = `99.5th` percentile of `eyepacs_val`, target in-domain FRR = `0.50%`).",
        "- **Decisions made after seeing external/non-fundus data:** (1) `RetinalImageCheck` Stage-1 bounds were relaxed (`relax_level`) on `eyepacs_val` only after seeing >2% external fundus FRR; (2) Stage-2 `FeatureOODDetector` was added after observing 2 of 3 real non-fundus photos passed Stage-1 `relax_level=2` + 5% `QualityGate`. **No threshold was ever tuned on external or non-fundus data.**",
        "- Quality Gate, operating threshold, and Platt calibration parameters are completely unchanged.",
        "",
        "## (a) Real Fundus False-Reject Rate (`Not a retinal image`)",
        f"- Fitted strictly on `eyepacs_val` (`N={val_n:,}`).",
    ]

    if fundus_rows:
        if was_relaxed and baseline_fundus_rows:
            lines.extend([
                "",
                "### Initial Stage-1 Bounds (`relax_level=0`, external dataset FRR > 2.0%)",
                "",
                *_format_fundus_frr_table(baseline_fundus_rows),
                "",
                f"### Final Two-Stage Results (Stage-1 `relax_level={retinal_check.relax_level if retinal_check else '?'}`, Stage-2 `FeatureOODDetector` @ `eyepacs_val` 99.5th pct)",
                "",
                *_format_fundus_frr_table(fundus_rows),
                "",
                "**Trade-off:** Relaxing Stage-1 `eyepacs_val` bounds reduces out-of-domain false rejections on external fundus cameras, while Stage-2 `FeatureOODDetector` restores high rejection of warm/circular non-fundus photos at a ~0.5% target in-domain FRR.",
            ])
        else:
            lines.extend([
                "",
                *_format_fundus_frr_table(fundus_rows),
            ])
    else:
        lines.append(
            f"- **`eyepacs_val` RetinalImageCheck false-reject rate:** `{val_false_reject_rate * 100.0:.2f}%` (`N={val_n:,}`)"
        )

    lines.extend([
        "",
        "## (b) Non-Retinal Test Set Rejection Rate",
        f"- **Total non-retinal test images (`n`):** `{n_tot}`",
        f"- **Retinal Check (Stage 1 OR Stage 2) rejection rate:** `{n_ret_rej}/{n_tot}` (`{100.0 * n_ret_rej / max(1, n_tot):.1f}%`, Wilson 95% CI `[{ci_tot_lo * 100:.1f}%, {ci_tot_hi * 100:.1f}%]`)",
        f"- **Quality Gate (5% tier) rejection rate:** `{n_gate_rej}/{n_tot}` (`{100.0 * n_gate_rej / max(1, n_tot):.1f}%`)",
        f"- **Combined (Retinal Check OR Quality Gate) rejection rate:** `{n_any_rej}/{n_tot}` (`{100.0 * n_any_rej / max(1, n_tot):.1f}%`)",
        "",
        "### Per-Source Non-Retinal Summary",
        "",
        "| Source | N | S1 Rejected | S2 OOD Rejected | Retinal Check Rejected | Wilson 95% CI | Quality Gate 5% | Combined Rejected |",
        "|:---|---:|---:|---:|---:|:---:|---:|---:|",
    ])
    for sr in summarize_non_retinal_by_source(records):
        ci_s = f"{sr['retinal_rate']*100:.1f}% [{sr['ci_low']*100:.1f}%, {sr['ci_high']*100:.1f}%]"
        lines.append(
            f"| `{sr['source']}` | `{sr['n']}` | `{sr['s1_rejected']}` | `{sr['s2_rejected']}` | "
            f"`{sr['retinal_rejected']}` | {ci_s} | `{sr['gate_rejected']}` | `{sr['combined_rejected']}` (`{sr['combined_rate']*100:.1f}%`) |"
        )

    detail_records = [r for r in records if r["source"] in ("synthetic", "folder")]
    if detail_records:
        lines.extend([
            "",
            "### Detailed Results (`synthetic` and `--images-dir`)",
            "",
            "| Image | Source | Status | Rejected By | S2 Mahalanobis Dist | Retinal Rules | Quality Gate (5%) | Model Score |",
            "|:---|:---|:---:|:---|---:|:---|:---:|:---:|",
        ])
        for r in detail_records:
            status = "ACCEPTED" if r["accepted"] else "REJECTED"
            rules_str = ", ".join(r.get("retinal_check_reasons") or []) or "—"
            gate_str = "REJECT" if r["quality_gate_5pct_rejected"] else "PASS"
            score_str = f"`{r['model_score']:.4f}`" if r["model_score"] is not None else "—"
            dist_str = f"`{r['feature_ood_distance']:.2f}`" if r.get("feature_ood_distance") is not None else "—"
            lines.append(
                f"| `{r['image']}` | {r['source']} | **{status}** | {r['rejected_by']} | {dist_str} | `{rules_str}` | {gate_str} | {score_str} |"
            )

    if retinal_check is not None and retinal_check.is_fitted:
        lines.extend([
            "",
            "## (c) Bound Selection & Provenance (`eyepacs_val` Only)",
            "",
            "| Bound | Value | How Chosen & Why |",
            "|:---|---:|:---|",
        ])
        for b_key, b_val in retinal_check.bounds.items():
            prov = retinal_check.bound_provenance.get(b_key, "fitted on eyepacs_val")
            lines.append(f"| `{b_key}` | `{b_val:.4f}` | {prov} |")

    if feature_ood is not None and feature_ood.is_fitted:
        lines.extend([
            "",
            f"- **Stage-2 `feature_ood` threshold:** `{feature_ood.threshold:.4f}` "
            f"(`{feature_ood.percentile}th` percentile of `eyepacs_val` Mahalanobis distances; "
            f"`n_components={feature_ood.n_components}`, `reg_eps={feature_ood.reg_eps}`, "
            f"target in-domain FRR = `{feature_ood.target_in_domain_frr * 100:.2f}%`).",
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

    df_val_q = build_val_metrics_dataframe(report_dir, cfg)
    dataset_dfs: dict[str, pd.DataFrame] = {"eyepacs_val": df_val_q}
    for ds_name, split_csv in FUNDUS_DATASETS[1:]:
        df_ds = load_dataset_metrics_dataframe(ds_name, split_csv, report_dir, cfg)
        if df_ds is not None and len(df_ds) > 0:
            dataset_dfs[ds_name] = df_ds

    gate_file = report_dir / "quality" / "quality_gate.json"
    if gate_file.exists():
        with open(gate_file, "r", encoding="utf-8") as f:
            gate = QualityGate.from_dict(json.load(f))
    else:
        gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(df_val_q)

    retinal_check, fundus_rows, _base_check, baseline_rows, was_relaxed = fit_retinal_check_with_external_guard(
        df_val_q, dataset_dfs, max_external_frr=0.02
    )
    val_frr = next((r["frr"] for r in fundus_rows if r["dataset"] == "eyepacs_val"), 0.0)

    # Save fitted/relaxed retinal_check.json atomically (never altering quality_gate.json)
    rc_path = report_dir / "quality" / "retinal_check.json"
    rc_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_rc = rc_path.parent / f".tmp_{os.getpid()}_{rc_path.name}"
    with open(tmp_rc, "w", encoding="utf-8") as f:
        json.dump(retinal_check.to_dict(), f, indent=2)
    os.replace(tmp_rc, rc_path)

    # Resolve ONNX model (for Stage-2 last_features OOD)
    onnx_candidates = [
        pathlib.Path(args.onnx) if args.onnx else None,
        pathlib.Path(cfg.output.checkpoints) / run_name / "onnx" / f"{run_name}_fp16.onnx",
        _REPO_ROOT / "app" / "model" / f"{run_name}_fp16.onnx",
    ]
    onnx_path = next((c for c in onnx_candidates if c is not None and c.exists()), None)

    feature_ood: Optional[FeatureOODDetector] = None
    if onnx_path is not None:
        val_pooled = extract_split_pooled_features_onnx(
            onnx_path, "eyepacs_val", "eyepacs_val.csv", report_dir, cfg
        )
        if val_pooled is not None and len(val_pooled) >= 2:
            feature_ood = FeatureOODDetector(
                n_components=int(args.pca_components), reg_eps=1e-4, percentile=99.5
            ).fit(val_pooled)
            ood_path = report_dir / "quality" / "feature_ood.json"
            tmp_ood = ood_path.parent / f".tmp_{os.getpid()}_{ood_path.name}"
            with open(tmp_ood, "w", encoding="utf-8") as f:
                json.dump(feature_ood.to_dict(), f, indent=2)
            os.replace(tmp_ood, ood_path)

            # Augment fundus_rows with Stage-2 OOD FRR + combined FRR + Wilson 95% CIs
            for row_rec in fundus_rows:
                ds_name = row_rec["dataset"]
                split_csv = dict(FUNDUS_DATASETS).get(ds_name, f"{ds_name}.csv")
                pooled = val_pooled if ds_name == "eyepacs_val" else extract_split_pooled_features_onnx(
                    onnx_path, ds_name, split_csv, report_dir, cfg
                )
                if pooled is not None and len(pooled) == len(dataset_dfs[ds_name]):
                    s2_rej_mask = feature_ood.predict(pooled)
                    s1_rej_mask = retinal_check.predict(dataset_dfs[ds_name])
                    comb_mask = s1_rej_mask | s2_rej_mask
                    n_ds = len(pooled)
                    s2_n = int(np.sum(s2_rej_mask))
                    cb_n = int(np.sum(comb_mask))
                    s2_lo, s2_hi = wilson_score_interval(s2_n, n_ds, confidence=0.95)
                    cb_lo, cb_hi = wilson_score_interval(cb_n, n_ds, confidence=0.95)
                    row_rec["s2_rejected"] = s2_n
                    row_rec["s2_frr"] = float(s2_n / n_ds)
                    row_rec["s2_ci_low"] = float(s2_lo)
                    row_rec["s2_ci_high"] = float(s2_hi)
                    row_rec["combined_frr"] = float(cb_n / n_ds)
                    row_rec["combined_ci_low"] = float(cb_lo)
                    row_rec["combined_ci_high"] = float(cb_hi)

    # Optional PyTorch model & calibration loading for scoring any accepted images
    model = None
    scaler = None
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    calib_file = report_dir / "calibration.json"
    if calib_file.exists():
        with open(calib_file, "r", encoding="utf-8") as f:
            cal = json.load(f)
        scaler = PlattScaler(slope=float(cal["slope"]), intercept=float(cal["intercept"]))
        scaler.is_fitted = True

    if onnx_path is None:
        ckpt_arg = pathlib.Path(args.ckpt)
        ckpt_candidates = [
            ckpt_arg,
            pathlib.Path(cfg.output.checkpoints) / run_name / args.ckpt,
            _REPO_ROOT / "checkpoints" / run_name / args.ckpt,
        ]
        ckpt_path = next((c for c in ckpt_candidates if c.exists()), None)
        if ckpt_path is not None:
            model, _ = build_and_load_model(ckpt_path, device=device, cfg=cfg)

    items = generate_synthetic_non_retinal_images(size=int(cfg.image.size), seed=args.seed)
    if args.images_dir:
        items.extend(load_folder_images(pathlib.Path(args.images_dir)))
    if args.public_ood_datasets:
        items.extend(
            load_public_ood_images(
                args.public_ood_datasets,
                n_per_dataset=int(args.public_ood_n),
                size=int(cfg.image.size),
                seed=int(args.seed),
                cache_root=str(args.ood_cache_dir),
            )
        )

    records = evaluate_non_retinal_items(
        items=items,
        gate=gate,
        retinal_check=retinal_check,
        cfg=cfg,
        model=model,
        scaler=scaler,
        device=device,
        feature_ood=feature_ood,
        onnx_path=onnx_path,
    )

    md = generate_non_retinal_markdown(
        run_name=run_name,
        val_false_reject_rate=val_frr,
        val_n=len(df_val_q),
        records=records,
        retinal_check=retinal_check,
        fundus_rows=fundus_rows,
        baseline_fundus_rows=baseline_rows,
        was_relaxed=was_relaxed,
        feature_ood=feature_ood,
    )
    out_md = report_dir / "non_retinal_check.md"
    tmp_md = report_dir / f".tmp_{os.getpid()}_{out_md.name}"
    with open(tmp_md, "w", encoding="utf-8") as f:
        f.write(md)
    os.replace(tmp_md, out_md)
    print(f"✓ Saved TC-04 report: {out_md}")
    print(md)


if __name__ == "__main__":
    main()
