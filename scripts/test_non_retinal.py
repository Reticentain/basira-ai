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
from basira.data.preprocess import crop_and_enhance, to_tensor_and_normalize
from basira.eval.calibration import PlattScaler
from basira.eval.inference import build_and_load_model
from basira.eval.quality import QualityGate, RetinalImageCheck, compute_image_quality_metrics


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TC-04: Evaluate non-retinal images against Stage-1 preprocessing, 5% Quality Gate, and RetinalImageCheck.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-name", type=str, default="b0_referable_augrobust_s42", help="Run name.")
    parser.add_argument("--ckpt", type=str, default="best.pt", help="Checkpoint filename or path.")
    parser.add_argument("--images-dir", type=str, default=None, help="Optional folder of non-fundus images.")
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


def build_val_metrics_dataframe(report_dir: pathlib.Path, cfg: Any) -> pd.DataFrame:
    """Load or compute eyepacs_val quality metrics (strictly on eyepacs_val only)."""
    val_q_csv = report_dir / "quality" / "eyepacs_val_quality.csv"
    if val_q_csv.exists():
        df_q = pd.read_csv(val_q_csv)
        if {"noise_sigma", "rg_ratio", "rb_ratio", "retina_fill_fraction"}.issubset(df_q.columns):
            if "corner_black_fraction" not in df_q.columns:
                df_q = df_q.copy()
                df_q["corner_black_fraction"] = 1.0
            return df_q

    val_pred_csv = report_dir / "eyepacs_val_predictions.csv"
    if not val_pred_csv.exists():
        raise FileNotFoundError(
            f"Neither '{val_q_csv}' nor '{val_pred_csv}' found to fit eyepacs_val checks."
        )
    df_preds = pd.read_csv(val_pred_csv)
    rows = []
    for _, row in df_preds.iterrows():
        iid = str(row["image_id"]).strip()
        src = resolve_cache_source(str(row.get("source", "eyepacs_val")))
        cp = cache_path(src, iid, cfg)
        if cp.exists():
            with Image.open(cp) as pimg:
                rows.append(compute_image_quality_metrics(np.array(pimg.convert("RGB"))))
    if not rows:
        raise RuntimeError("No cached eyepacs_val images found to fit RetinalImageCheck.")
    return pd.DataFrame(rows)


def evaluate_non_retinal_items(
    items: list[tuple[str, str, np.ndarray]],
    gate: QualityGate,
    retinal_check: RetinalImageCheck,
    cfg: Any,
    model: Optional[torch.nn.Module] = None,
    scaler: Optional[PlattScaler] = None,
    device: Optional[torch.device] = None,
) -> list[dict[str, Any]]:
    """Run Stage-1 preprocessing, Quality Gate (5%), RetinalImageCheck, and optional model scoring."""
    size = int(cfg.image.size)
    apply_clahe = bool(cfg.image.apply_clahe)
    clip = float(cfg.image.clahe_clip_limit)
    grid = tuple(int(x) for x in cfg.image.clahe_tile_grid)
    mean = tuple(float(x) for x in cfg.image.mean)
    std = tuple(float(x) for x in cfg.image.std)

    results: list[dict[str, Any]] = []
    for name, source_kind, raw_rgb in items:
        preprocessed = crop_and_enhance(
            raw_rgb,
            target_size=size,
            apply_clahe=apply_clahe,
            clahe_clip_limit=clip,
            clahe_tile_grid=grid,
            tol=10,
        )
        qm = compute_image_quality_metrics(preprocessed)
        df_single = pd.DataFrame([qm])

        ret_res = retinal_check.check_single(qm)
        gate_dec = gate.predict(df_single)
        gate_rejected = bool(gate_dec.get("is_reject_5%", [False])[0])
        ret_rejected = bool(ret_res["rejected"])

        rejected_by: list[str] = []
        if ret_rejected:
            rejected_by.append("RetinalImageCheck (Not a retinal image)")
        if gate_rejected:
            rejected_by.append("QualityGate 5%")

        accepted = not (ret_rejected or gate_rejected)
        model_score: Optional[float] = None
        if accepted and model is not None:
            t = to_tensor_and_normalize(preprocessed, mean=mean, std=std).unsqueeze(0)
            if device is not None:
                t = t.to(device)
            with torch.no_grad():
                logit = float(model(t).view(-1)[0].item())
            model_score = float(scaler.predict_proba(np.array([logit]))[0]) if scaler is not None else float(1.0 / (1.0 + np.exp(-logit)))

        results.append({
            "image": name,
            "source": source_kind,
            "accepted": accepted,
            "retinal_check_rejected": ret_rejected,
            "retinal_check_reasons": ret_res["reasons"],
            "quality_gate_5pct_rejected": gate_rejected,
            "rejected_by": "; ".join(rejected_by) if rejected_by else "—",
            "model_score": model_score,
            "metrics": qm,
        })
    return results


def generate_non_retinal_markdown(
    run_name: str,
    val_false_reject_rate: float,
    val_n: int,
    records: list[dict[str, Any]],
) -> str:
    """Format TC-04 report markdown."""
    n_tot = len(records)
    n_ret_rej = sum(1 for r in records if r["retinal_check_rejected"])
    n_gate_rej = sum(1 for r in records if r["quality_gate_5pct_rejected"])
    n_any_rej = sum(1 for r in records if not r["accepted"])

    lines = [
        f"# Basira AI — TC-04: Non-Retinal Image Check (`{run_name}`)",
        "",
        "## Summary",
        f"- **Non-retinal test images:** `{n_tot}`",
        f"- **Quality Gate (5% tier) rejection rate:** `{n_gate_rej}/{n_tot}` (`{100.0 * n_gate_rej / max(1, n_tot):.1f}%`)",
        f"- **RetinalImageCheck rejection rate (`Not a retinal image`):** `{n_ret_rej}/{n_tot}` (`{100.0 * n_ret_rej / max(1, n_tot):.1f}%`)",
        f"- **Combined rejection rate:** `{n_any_rej}/{n_tot}` (`{100.0 * n_any_rej / max(1, n_tot):.1f}%`)",
        f"- **`eyepacs_val` RetinalImageCheck false-reject rate:** `{val_false_reject_rate * 100.0:.2f}%` (on `N={val_n:,}` `eyepacs_val` images; fitted strictly on `eyepacs_val`)",
        "",
        "## Per-Image Results",
        "",
        "| Image | Source | Status | Rejected By | Retinal Check | Quality Gate (5%) | Model Score |",
        "|:---|:---|:---:|:---|:---:|:---:|:---:|",
    ]

    for r in records:
        status = "ACCEPTED" if r["accepted"] else "REJECTED"
        ret_str = "Not a retinal image" if r["retinal_check_rejected"] else "PASS"
        gate_str = "REJECT" if r["quality_gate_5pct_rejected"] else "PASS"
        score_str = f"`{r['model_score']:.4f}`" if r["model_score"] is not None else "—"
        lines.append(
            f"| `{r['image']}` | {r['source']} | **{status}** | {r['rejected_by']} | {ret_str} | {gate_str} | {score_str} |"
        )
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

    gate_file = report_dir / "quality" / "quality_gate.json"
    if gate_file.exists():
        with open(gate_file, "r", encoding="utf-8") as f:
            gate = QualityGate.from_dict(json.load(f))
    else:
        gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(df_val_q)

    retinal_check = RetinalImageCheck().fit(df_val_q)
    val_rejected = retinal_check.predict(df_val_q)
    val_frr = float(np.mean(val_rejected)) if len(val_rejected) > 0 else 0.0

    # Optional model & calibration loading for scoring any accepted images
    model = None
    scaler = None
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    calib_file = report_dir / "calibration.json"
    if calib_file.exists():
        with open(calib_file, "r", encoding="utf-8") as f:
            cal = json.load(f)
        scaler = PlattScaler(slope=float(cal["slope"]), intercept=float(cal["intercept"]))
        scaler.is_fitted = True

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

    records = evaluate_non_retinal_items(
        items=items,
        gate=gate,
        retinal_check=retinal_check,
        cfg=cfg,
        model=model,
        scaler=scaler,
        device=device,
    )

    md = generate_non_retinal_markdown(
        run_name=run_name,
        val_false_reject_rate=val_frr,
        val_n=len(df_val_q),
        records=records,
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
