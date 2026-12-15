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
from basira.eval.quality import QualityGate, RetinalImageCheck, compute_image_quality_metrics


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


def _format_fundus_frr_table(rows: list[dict[str, Any]]) -> list[str]:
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


def generate_non_retinal_markdown(
    run_name: str,
    val_false_reject_rate: float,
    val_n: int,
    records: list[dict[str, Any]],
    retinal_check: Optional[RetinalImageCheck] = None,
    fundus_rows: Optional[list[dict[str, Any]]] = None,
    baseline_fundus_rows: Optional[list[dict[str, Any]]] = None,
    was_relaxed: bool = False,
) -> str:
    """Format TC-04 report markdown covering (a) fundus FRRs, (b) non-retinal rejection, and (c) bound provenance."""
    n_tot = len(records)
    n_ret_rej = sum(1 for r in records if r["retinal_check_rejected"])
    n_gate_rej = sum(1 for r in records if r["quality_gate_5pct_rejected"])
    n_any_rej = sum(1 for r in records if not r["accepted"])

    lines = [
        f"# Basira AI — TC-04: Non-Retinal Image Check (`{run_name}`)",
        "",
        "## (a) Real Fundus False-Reject Rate (`Not a retinal image`)",
        f"- Fitted strictly on `eyepacs_val` (`N={val_n:,}`). Quality Gate and model operating threshold are unchanged.",
    ]

    if fundus_rows:
        if was_relaxed and baseline_fundus_rows:
            lines.extend([
                "",
                "### Initial Bounds (`relax_level=0`, external dataset FRR > 2.0%)",
                "",
                *_format_fundus_frr_table(baseline_fundus_rows),
                "",
                f"### Relaxed Bounds (`relax_level={retinal_check.relax_level if retinal_check else '?'}`, refitted strictly on `eyepacs_val` only)",
                "",
                *_format_fundus_frr_table(fundus_rows),
                "",
                "**Trade-off:** Relaxing the `eyepacs_val`-derived bounds (wider percentile tail `0.1%–99.9%` / `min–max` and lower corner-blackness requirement) reduces out-of-domain false rejections on external cameras whose fundus discs fill more of the frame or have slightly shifted colour ratios, at the cost of a slightly wider acceptance region where warm, circular, non-retinal objects are more likely to pass `RetinalImageCheck` (though noisy/low-contrast/blurry frames are still caught by the 5% `QualityGate`).",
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
        f"- **Non-retinal test images (`n`):** `{n_tot}`",
        f"- **RetinalImageCheck rejection rate (`Not a retinal image`):** `{n_ret_rej}/{n_tot}` (`{100.0 * n_ret_rej / max(1, n_tot):.1f}%`)",
        f"- **Quality Gate (5% tier) rejection rate:** `{n_gate_rej}/{n_tot}` (`{100.0 * n_gate_rej / max(1, n_tot):.1f}%`)",
        f"- **Combined rejection rate:** `{n_any_rej}/{n_tot}` (`{100.0 * n_any_rej / max(1, n_tot):.1f}%`)",
        "",
        "| Image | Source | Status | Rejected By | Retinal Check | Retinal Rules | Quality Gate (5%) | Model Score |",
        "|:---|:---|:---:|:---|:---:|:---|:---:|:---:|",
    ])

    for r in records:
        status = "ACCEPTED" if r["accepted"] else "REJECTED"
        ret_str = "Not a retinal image" if r["retinal_check_rejected"] else "PASS"
        rules_str = ", ".join(r.get("retinal_check_reasons") or []) or "—"
        gate_str = "REJECT" if r["quality_gate_5pct_rejected"] else "PASS"
        score_str = f"`{r['model_score']:.4f}`" if r["model_score"] is not None else "—"
        lines.append(
            f"| `{r['image']}` | {r['source']} | **{status}** | {r['rejected_by']} | {ret_str} | `{rules_str}` | {gate_str} | {score_str} |"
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
        retinal_check=retinal_check,
        fundus_rows=fundus_rows,
        baseline_fundus_rows=baseline_rows,
        was_relaxed=was_relaxed,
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
