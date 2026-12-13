"""
scripts/check_pwa_gate_parity.py
================================
Gate parity check for the PWA:
Compares the 5% Quality Gate (composite_score, noise_sigma, accept/reject)
between Python (`src/basira/eval/quality.py`) and JS (`app/js/quality_gate.js`)
on cached 256x256 images:
  - 200 eyepacs_val images
  - 50 aptos_deduped images
  - 50 messidor2_test images
  - 50 idrid_test images

Writes `reports/<run-name>/pwa_gate_parity.md` and `pwa_gate_parity.json`.

Usage:
    python scripts/check_pwa_gate_parity.py --run-name b0_referable_augrobust_s42
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.data.cache import cache_path, sync_image_cfg_from_cache_tag
from basira.data.dataset import resolve_cache_source
from basira.data.loaders import read_split_csv
from basira.eval.inference import find_split_file
from basira.eval.quality import QualityGate, compute_image_quality_metrics


def save_text_atomic(content: str, path: pathlib.Path) -> None:
    """Write text atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


DATASET_SPECS: list[tuple[str, str, int]] = [
    ("eyepacs_val", "eyepacs_val.csv", 200),
    ("aptos_deduped", "aptos_deduped.csv", 50),
    ("messidor2_test", "messidor2_test.csv", 50),
    ("idrid_test", "idrid_test.csv", 50),
]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Python QualityGate vs PWA JS quality_gate.js on cached 256x256 images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-name", type=str, default="b0_referable_augrobust_s42", help="Run name.")
    parser.add_argument("--val-n", type=int, default=200, help="Images to sample from eyepacs_val.")
    parser.add_argument("--other-n", type=int, default=50, help="Images to sample from aptos, messidor2, idrid.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling.")
    parser.add_argument("--report-dir", type=str, default=None, help="Report directory override.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides.")
    return parser.parse_args(argv)


def load_gate_for_parity(report_dir: pathlib.Path, run_name: str) -> tuple[QualityGate, dict[str, Any]]:
    """
    Load frozen 5% QualityGate thresholds without modifying them.
    Prefers model_card.json if populated, otherwise quality/quality_gate.json.
    """
    card_file = report_dir / "model_card.json"
    gate_file = report_dir / "quality" / "quality_gate.json"

    if card_file.exists():
        with open(card_file, "r", encoding="utf-8") as f:
            card = json.load(f)
        qg = card.get("quality_gate") or {}
        if qg.get("composite_score_threshold") is not None and qg.get("noise_sigma_threshold") is not None and qg.get("stats"):
            gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15))
            gate.stats = {k: float(v) for k, v in qg["stats"].items()}
            gate.thresholds = {"reject_5%": float(qg["composite_score_threshold"])}
            gate.noise_thresholds = {"reject_5%": float(qg["noise_sigma_threshold"])}
            gate.is_fitted = True
            return gate, qg

    if gate_file.exists():
        with open(gate_file, "r", encoding="utf-8") as f:
            gate = QualityGate.from_dict(json.load(f))
        if gate.is_fitted and gate.thresholds.get("reject_5%") is not None and gate.noise_thresholds.get("reject_5%") is not None:
            qg_cfg = {
                "tier": "reject_5%",
                "composite_score_threshold": float(gate.thresholds["reject_5%"]),
                "noise_sigma_threshold": float(gate.noise_thresholds["reject_5%"]),
                "stats": {k: float(v) for k, v in gate.stats.items()},
            }
            return gate, qg_cfg

    raise RuntimeError(
        f"No fitted 5% QualityGate thresholds found in '{report_dir}'. "
        f"Run `python scripts/quality_analysis.py --run-name {run_name} --recompute` first."
    )


def run_js_gate_batch(
    images_rgb: list[np.ndarray],
    gate_cfg: dict[str, Any],
    size: int = 256,
) -> list[dict[str, Any]]:
    """Run app/js/quality_gate.js via Node on a list of (H, W, 3) uint8 RGB arrays."""
    runner_path = _REPO_ROOT / "scripts" / "js_gate_runner.mjs"
    payload = {
        "size": int(size),
        "quality_gate": gate_cfg,
        "images_hex": [np.ascontiguousarray(img, dtype=np.uint8).tobytes().hex() for img in images_rgb],
    }

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".json", prefix="basira_gate_parity_")
    os.close(tmp_fd)
    try:
        with open(tmp_name, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        proc = subprocess.run(
            ["node", str(runner_path), tmp_name],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def compare_python_vs_js_gate(
    dataset_name: str,
    images_rgb: list[np.ndarray],
    gate: QualityGate,
    gate_cfg: dict[str, Any],
    size: int = 256,
) -> dict[str, Any]:
    """Compare Python QualityGate vs JS quality_gate.js on a batch of cached RGB images."""
    if not images_rgb:
        return {
            "dataset": dataset_name,
            "n_images": 0,
            "mean_abs_diff_composite": 0.0,
            "max_abs_diff_composite": 0.0,
            "mean_abs_diff_noise_sigma": 0.0,
            "max_abs_diff_noise_sigma": 0.0,
            "n_disagreements": 0,
            "disagreement_pct": 0.0,
            "n_within_1pct_threshold": 0,
            "py_reject_rate_pct": 0.0,
            "js_reject_rate_pct": 0.0,
        }

    py_metrics = [compute_image_quality_metrics(img, fill_holes=True) for img in images_rgb]
    df_m = pd.DataFrame(py_metrics)
    py_dec = gate.predict(df_m)
    py_scores = np.asarray(py_dec["quality_score"], dtype=np.float64)
    py_noise = df_m["noise_sigma"].values.astype(np.float64)
    py_rej = np.asarray(py_dec["is_reject_5%"], dtype=bool)

    js_res = run_js_gate_batch(images_rgb, gate_cfg=gate_cfg, size=size)
    js_scores = np.array([float(r["composite_score"]) for r in js_res], dtype=np.float64)
    js_noise = np.array([float(r["noise_sigma"]) for r in js_res], dtype=np.float64)
    js_rej = np.array([bool(r["rejected"]) for r in js_res], dtype=bool)

    comp_diffs = np.abs(py_scores - js_scores)
    noise_diffs = np.abs(py_noise - js_noise)
    disagreements = py_rej != js_rej

    thresh_comp = float(gate_cfg["composite_score_threshold"])
    thresh_noise = float(gate_cfg["noise_sigma_threshold"])
    comp_tol = 0.01 * max(1.0, abs(thresh_comp))
    noise_tol = 0.01 * max(1e-6, abs(thresh_noise))

    n_within_1pct = 0
    for idx in np.where(disagreements)[0]:
        near_comp = abs(py_scores[idx] - thresh_comp) <= comp_tol or abs(js_scores[idx] - thresh_comp) <= comp_tol
        near_noise = abs(py_noise[idx] - thresh_noise) <= noise_tol or abs(js_noise[idx] - thresh_noise) <= noise_tol
        if near_comp or near_noise:
            n_within_1pct += 1

    n = len(images_rgb)
    n_dis = int(np.sum(disagreements))
    return {
        "dataset": dataset_name,
        "n_images": n,
        "mean_abs_diff_composite": float(np.mean(comp_diffs)),
        "max_abs_diff_composite": float(np.max(comp_diffs)),
        "mean_abs_diff_noise_sigma": float(np.mean(noise_diffs)),
        "max_abs_diff_noise_sigma": float(np.max(noise_diffs)),
        "n_disagreements": n_dis,
        "disagreement_pct": float(100.0 * n_dis / n),
        "n_within_1pct_threshold": n_within_1pct,
        "py_reject_rate_pct": float(100.0 * np.mean(py_rej)),
        "js_reject_rate_pct": float(100.0 * np.mean(js_rej)),
    }


def generate_gate_parity_markdown(
    run_name: str,
    gate_cfg: dict[str, Any],
    dataset_rows: list[dict[str, Any]],
) -> str:
    """Format Python vs PWA JS 5% Quality Gate parity report."""
    tot_n = sum(r["n_images"] for r in dataset_rows)
    tot_dis = sum(r["n_disagreements"] for r in dataset_rows)
    tot_1pct = sum(r["n_within_1pct_threshold"] for r in dataset_rows)
    overall_dis_pct = (100.0 * tot_dis / tot_n) if tot_n > 0 else 0.0
    mean_comp_diff = (
        sum(r["mean_abs_diff_composite"] * r["n_images"] for r in dataset_rows) / tot_n
        if tot_n > 0
        else 0.0
    )
    mean_noise_diff = (
        sum(r["mean_abs_diff_noise_sigma"] * r["n_images"] for r in dataset_rows) / tot_n
        if tot_n > 0
        else 0.0
    )

    lines = [
        f"# Basira AI — PWA 5% Quality Gate Parity (`{run_name}`)",
        "",
        "Compares Python (`src/basira/eval/quality.py`) vs PWA JS (`app/js/quality_gate.js`) on cached 256x256 images using frozen `eyepacs_val` 5% gate thresholds.",
        "",
        f"- **Composite Score 5% Threshold:** `{gate_cfg['composite_score_threshold']:.6f}`",
        f"- **Noise Sigma 5% Threshold:** `{gate_cfg['noise_sigma_threshold']:.6f}`",
        f"- **Total Images Evaluated:** `{tot_n}`",
        f"- **Overall Mean |Δ Composite Score|:** `{mean_comp_diff:.6f}`",
        f"- **Overall Mean |Δ Noise Sigma|:** `{mean_noise_diff:.6f}`",
        f"- **Overall Accept/Reject Disagreements:** `{tot_dis}/{tot_n}` (`{overall_dis_pct:.2f}%`, `{tot_1pct}` within 1% of threshold)",
        "",
        "| Dataset | N | Mean |Δ Composite| | Max |Δ Composite| | Mean |Δ Noise Sigma| | Max |Δ Noise Sigma| | Py Reject % | JS Reject % | Disagreements | Disagreement % | Within 1% of Threshold |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in dataset_rows:
        lines.append(
            f"| `{r['dataset']}` | `{r['n_images']}` | "
            f"`{r['mean_abs_diff_composite']:.6f}` | `{r['max_abs_diff_composite']:.6f}` | "
            f"`{r['mean_abs_diff_noise_sigma']:.6f}` | `{r['max_abs_diff_noise_sigma']:.6f}` | "
            f"`{r['py_reject_rate_pct']:.2f}%` | `{r['js_reject_rate_pct']:.2f}%` | "
            f"`{r['n_disagreements']}` | `{r['disagreement_pct']:.2f}%` | `{r['n_within_1pct_threshold']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.set:
        apply_overrides(cfg, args.set)
    sync_image_cfg_from_cache_tag(cfg)

    run_name = args.run_name.strip()
    report_dir = pathlib.Path(args.report_dir) if args.report_dir else pathlib.Path(cfg.output.reports) / run_name
    report_dir.mkdir(parents=True, exist_ok=True)

    gate, gate_cfg = load_gate_for_parity(report_dir, run_name=run_name)
    size = int(cfg.image.size)

    specs = [
        ("eyepacs_val", "eyepacs_val.csv", int(args.val_n)),
        ("aptos_deduped", "aptos_deduped.csv", int(args.other_n)),
        ("messidor2_test", "messidor2_test.csv", int(args.other_n)),
        ("idrid_test", "idrid_test.csv", int(args.other_n)),
    ]

    dataset_rows: list[dict[str, Any]] = []
    for ds_name, split_csv, n_target in specs:
        split_path = find_split_file(split_csv, cfg)
        df = read_split_csv(split_path)
        if len(df) > n_target:
            df = df.sample(n=n_target, random_state=args.seed).reset_index(drop=True)

        imgs: list[np.ndarray] = []
        for _, row in df.iterrows():
            iid = str(row["image_id"]).strip()
            src = resolve_cache_source(str(row.get("source", ds_name)))
            cp = cache_path(src, iid, cfg)
            if cp.exists():
                with Image.open(cp) as im:
                    imgs.append(np.array(im.convert("RGB"), dtype=np.uint8))

        rec = compare_python_vs_js_gate(ds_name, imgs, gate=gate, gate_cfg=gate_cfg, size=size)
        dataset_rows.append(rec)
        print(
            f"[{ds_name}] N={rec['n_images']} | mean|Δcomp|={rec['mean_abs_diff_composite']:.6f} | "
            f"mean|Δnoise|={rec['mean_abs_diff_noise_sigma']:.6f} | "
            f"disagreements={rec['n_disagreements']} ({rec['disagreement_pct']:.2f}%)"
        )

    md = generate_gate_parity_markdown(run_name, gate_cfg, dataset_rows)
    save_text_atomic(md, report_dir / "pwa_gate_parity.md")
    save_text_atomic(
        json.dumps({"run_name": run_name, "quality_gate": gate_cfg, "datasets": dataset_rows}, indent=2),
        report_dir / "pwa_gate_parity.json",
    )
    print(f"\n✓ Saved gate parity report: {report_dir / 'pwa_gate_parity.md'}")


if __name__ == "__main__":
    main()
