"""
scripts/check_pwa_preprocess_parity.py
======================================
Stage-by-stage and raw-photo preprocessing parity check between Python
(`src/basira/data/preprocess.py`) and PWA JS (`app/js/preprocess.js`).

Produces:
  1. Stage-by-stage breakdown (border_crop, pad, resize, clahe, background_mask, normalize)
     on identical raw inputs, plus explanation of the 0.0246 cached-image re-crop diff.
  2. Raw-photo parity on ~20 original (uncached) fundus files (e.g. APTOS originals):
     mean/max tensor difference and fp16 ONNX logit difference.
  3. Markdown report at `reports/<run-name>/pwa_preprocess_parity.md`.

Usage:
    python scripts/check_pwa_preprocess_parity.py --run-name b0_referable_augrobust_s42 --raw-dir /path/to/aptos/train_images --onnx /path/to/fp16.onnx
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

import cv2
import numpy as np
from PIL import Image, ImageOps

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.data.cache import sync_image_cfg_from_cache_tag
from basira.data.preprocess import (
    apply_clahe_lab,
    crop_and_enhance,
    crop_black_borders,
    pad_to_square,
    to_tensor_and_normalize,
)


def save_text_atomic(content: str, path: pathlib.Path) -> None:
    """Write text atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage-by-stage and raw-photo parity check between Python and PWA JS preprocessing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-name", type=str, default="b0_referable_augrobust_s42", help="Run name.")
    parser.add_argument("--raw-dir", type=str, default=None, help="Directory of original uncached fundus images (e.g. APTOS).")
    parser.add_argument("--n", type=int, default=20, help="Number of raw fundus images to evaluate.")
    parser.add_argument("--max-decode-side", type=int, default=1024, help="Cap longest decoded side to match PWA decodeImageFileToRgba (<= 1024).")
    parser.add_argument("--onnx", type=str, default=None, help="Optional fp16 ONNX model path for logit parity.")
    parser.add_argument("--report-dir", type=str, default=None, help="Report directory override.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides.")
    return parser.parse_args(argv)


def cap_longest_side_pil(im: Image.Image, max_side: int = 1024) -> np.ndarray:
    """Apply EXIF orientation and cap longest side to max_side (matching PWA decodeImageFileToRgba)."""
    im_rgb = ImageOps.exif_transpose(im).convert("RGB")
    if max_side > 0 and max(im_rgb.size) > max_side:
        w, h = im_rgb.size
        scale = max_side / float(max(w, h))
        dst_w = max(1, int(round(w * scale)))
        dst_h = max(1, int(round(h * scale)))
        im_rgb = im_rgb.resize((dst_w, dst_h), Image.Resampling.BICUBIC)
    return np.array(im_rgb, dtype=np.uint8)


def run_js_preprocess_batch(
    images_rgb: list[np.ndarray],
    size: int = 256,
    apply_clahe: bool = True,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
    tol: int = 10,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> list[dict[str, Any]]:
    """Run scripts/js_preprocess_runner.mjs via Node on raw RGB images."""
    runner_path = _REPO_ROOT / "scripts" / "js_preprocess_runner.mjs"
    payload = {
        "size": int(size),
        "apply_clahe": bool(apply_clahe),
        "clahe_clip_limit": float(clip_limit),
        "clahe_tile_grid": [int(tile_grid[0]), int(tile_grid[1])],
        "tol": int(tol),
        "mean": [float(x) for x in mean],
        "std": [float(x) for x in std],
        "images": [
            {
                "height": int(im.shape[0]),
                "width": int(im.shape[1]),
                "rgb_hex": np.ascontiguousarray(im, dtype=np.uint8).tobytes().hex(),
            }
            for im in images_rgb
        ],
    }

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".json", prefix="basira_prep_parity_")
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


def compare_stage_by_stage(
    image_names: list[str],
    images_rgb: list[np.ndarray],
    size: int = 256,
    apply_clahe: bool = True,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
    tol: int = 10,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    onnx_path: Optional[pathlib.Path] = None,
) -> dict[str, Any]:
    """Compare Python vs JS preprocessing across every stage and end-to-end."""
    js_outputs = run_js_preprocess_batch(
        images_rgb,
        size=size,
        apply_clahe=apply_clahe,
        clip_limit=clip_limit,
        tile_grid=tile_grid,
        tol=tol,
        mean=mean,
        std=std,
    )

    sess = None
    in_name = None
    out_name = None
    if onnx_path is not None and onnx_path.exists():
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name

    stage_diffs: dict[str, list[float]] = {
        "border_crop": [],
        "pad": [],
        "resize": [],
        "clahe": [],
        "background_mask": [],
        "normalize": [],
    }
    per_image: list[dict[str, Any]] = []

    for name, raw_rgb, js_rec in zip(image_names, images_rgb, js_outputs):
        # 1. border_crop
        py_cropped, py_mask = crop_black_borders(raw_rgb, tol=tol)
        # Compute Python crop box (x, y, w, h) matching crop_black_borders logic
        ys_m, xs_m = np.where(py_mask > 0)
        py_crop_box = (
            [int(xs_m.min()), int(ys_m.min()), int(py_cropped.shape[1]), int(py_cropped.shape[0])]
            if xs_m.size > 0
            else [0, 0, int(raw_rgb.shape[1]), int(raw_rgb.shape[0])]
        )
        # Note: py_mask is already sliced to [top:bottom, left:right], so recover (left, top) via connectedComponents or raw comparison:
        gray_p = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2GRAY)
        bk = max(5, (min(raw_rgb.shape[:2]) // 100) * 2 + 1)
        ok = max(15, (min(raw_rgb.shape[:2]) // 50) * 2 + 1)
        bl_p = cv2.GaussianBlur(gray_p, (bk, bk), 0)
        _, rm_p = cv2.threshold(bl_p, tol, 255, cv2.THRESH_BINARY)
        cl_p = cv2.morphologyEx(rm_p, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok)))
        nl_p, _, st_p, _ = cv2.connectedComponentsWithStats(cl_p, connectivity=8)
        if nl_p >= 2:
            fg_a = st_p[1:, cv2.CC_STAT_AREA]
            ll = int(np.argmax(fg_a)) + 1
            if int(fg_a[np.argmax(fg_a)]) >= 0.02 * raw_rgb.shape[0] * raw_rgb.shape[1]:
                py_crop_box = [
                    int(st_p[ll, cv2.CC_STAT_LEFT]),
                    int(st_p[ll, cv2.CC_STAT_TOP]),
                    int(st_p[ll, cv2.CC_STAT_WIDTH]),
                    int(st_p[ll, cv2.CC_STAT_HEIGHT]),
                ]

        js_ch, js_cw = js_rec["cropped_shape"]
        js_cropped = np.frombuffer(bytes.fromhex(js_rec["cropped_hex"]), dtype=np.uint8).reshape(js_ch, js_cw, 3)
        if py_cropped.shape == js_cropped.shape:
            d_crop = float(np.mean(np.abs(py_cropped.astype(np.float64) - js_cropped.astype(np.float64))))
        else:
            d_crop = float("nan")
        stage_diffs["border_crop"].append(d_crop)

        # 2. pad
        py_sq = pad_to_square(py_cropped, 0)
        py_sq_mask = pad_to_square(py_mask[:, :, None], 0)[:, :, 0]
        ps = int(js_rec["padded_size"])
        js_sq = np.frombuffer(bytes.fromhex(js_rec["padded_hex"]), dtype=np.uint8).reshape(ps, ps, 3)
        if py_sq.shape == js_sq.shape:
            d_pad = float(np.mean(np.abs(py_sq.astype(np.float64) - js_sq.astype(np.float64))))
        else:
            d_pad = float("nan")
        stage_diffs["pad"].append(d_pad)

        # 3. resize
        interp = cv2.INTER_AREA if (py_sq.shape[0] >= size) else cv2.INTER_LINEAR
        py_res = cv2.resize(py_sq, (size, size), interpolation=interp)
        py_res_mask = cv2.resize(py_sq_mask, (size, size), interpolation=cv2.INTER_NEAREST)
        js_res = np.frombuffer(bytes.fromhex(js_rec["resized_hex"]), dtype=np.uint8).reshape(size, size, 3)
        d_res = float(np.mean(np.abs(py_res.astype(np.float64) - js_res.astype(np.float64))))
        stage_diffs["resize"].append(d_res)

        # 4. clahe
        py_clahe = apply_clahe_lab(py_res, clip_limit=clip_limit, tile_grid=tile_grid) if apply_clahe else py_res.copy()
        js_clahe = np.frombuffer(bytes.fromhex(js_rec["clahe_hex"]), dtype=np.uint8).reshape(size, size, 3)
        d_clahe = float(np.mean(np.abs(py_clahe.astype(np.float64) - js_clahe.astype(np.float64))))
        stage_diffs["clahe"].append(d_clahe)

        # 5. background_mask
        py_stage1 = crop_and_enhance(
            raw_rgb,
            target_size=size,
            apply_clahe=apply_clahe,
            clahe_clip_limit=clip_limit,
            clahe_tile_grid=tile_grid,
            tol=tol,
        )
        js_stage1 = np.frombuffer(bytes.fromhex(js_rec["stage1_hex"]), dtype=np.uint8).reshape(size, size, 3)
        d_mask = float(np.mean(np.abs(py_stage1.astype(np.float64) - js_stage1.astype(np.float64))))
        stage_diffs["background_mask"].append(d_mask)

        # 6. normalize (tensor)
        py_tensor = to_tensor_and_normalize(py_stage1, mean=mean, std=std).numpy()
        js_tensor = np.frombuffer(bytes.fromhex(js_rec["tensor_f32_hex"]), dtype=np.float32).reshape(3, size, size)
        t_diff = np.abs(py_tensor - js_tensor)
        mean_t_diff = float(np.mean(t_diff))
        max_t_diff = float(np.max(t_diff))
        stage_diffs["normalize"].append(mean_t_diff)

        logit_diff: Optional[float] = None
        if sess is not None and in_name is not None and out_name is not None:
            py_l = float(np.asarray(sess.run([out_name], {in_name: py_tensor[None, ...]})[0]).reshape(-1)[0])
            js_l = float(np.asarray(sess.run([out_name], {in_name: js_tensor[None, ...]})[0]).reshape(-1)[0])
            logit_diff = abs(py_l - js_l)

        per_image.append({
            "image": name,
            "raw_shape": list(raw_rgb.shape[:2]),
            "py_crop_box": py_crop_box,
            "js_crop_box": js_rec.get("crop_box"),
            "py_cropped_shape": list(py_cropped.shape[:2]),
            "js_cropped_shape": [js_ch, js_cw],
            "py_padded_shape": list(py_sq.shape[:2]),
            "js_padded_shape": [ps, ps],
            "stage_diffs": {
                "border_crop": d_crop,
                "pad": d_pad,
                "resize": d_res,
                "clahe": d_clahe,
                "background_mask": d_mask,
                "normalize": mean_t_diff,
            },
            "mean_abs_tensor_diff": mean_t_diff,
            "max_abs_tensor_diff": max_t_diff,
            "fp16_logit_diff": logit_diff,
        })

    stage_summary = {
        k: {
            "mean_abs_diff": float(np.nanmean(v)) if v else 0.0,
            "max_abs_diff": float(np.nanmax(v)) if v else 0.0,
        }
        for k, v in stage_diffs.items()
    }
    return {
        "n_images": len(images_rgb),
        "stage_summary": stage_summary,
        "mean_abs_tensor_diff": float(np.mean([r["mean_abs_tensor_diff"] for r in per_image])) if per_image else 0.0,
        "max_abs_tensor_diff": float(np.max([r["max_abs_tensor_diff"] for r in per_image])) if per_image else 0.0,
        "mean_fp16_logit_diff": (
            float(np.mean([r["fp16_logit_diff"] for r in per_image if r["fp16_logit_diff"] is not None]))
            if any(r["fp16_logit_diff"] is not None for r in per_image)
            else None
        ),
        "max_fp16_logit_diff": (
            float(np.max([r["fp16_logit_diff"] for r in per_image if r["fp16_logit_diff"] is not None]))
            if any(r["fp16_logit_diff"] is not None for r in per_image)
            else None
        ),
        "per_image": per_image,
    }


def generate_preprocess_parity_markdown(run_name: str, summary: dict[str, Any]) -> str:
    """Format stage-by-stage and raw-photo parity report markdown."""
    lines = [
        f"# Basira AI — PWA Preprocessing Parity (`{run_name}`)",
        "",
        "## Why Cached 256x256 Images Showed `0.0246` Mean Tensor Diff",
        "- In `tests/test_pwa_parity.mjs`, the 20 cached `eyepacs_val` PNGs had **already** completed Stage-1 (`crop_and_enhance` -> 256x256). Passing an already-cropped 256x256 image back into `cropAndEnhance(..., { applyClahe: false })` re-runs `cropBlackBorders` (`GaussianBlur` + `MORPH_OPEN(15x15)`), which erodes the outer 1–2 px rim of the 256x256 disc and resizes it back to 256x256 (`~1.4/255` grey levels -> `~0.0246` normalized tensor diff).",
        "- Below is the true paired stage-by-stage and raw-photo comparison when Python (`src/basira/data/preprocess.py`) and JS (`app/js/preprocess.js`) start from the **same** uncached input.",
        "",
        f"## Stage-by-Stage Breakdown (`N = {summary['n_images']}` raw images)",
        "",
        "| Stage | Unit | Mean |Δ| | Max |Δ| |",
        "|:---|:---|---:|---:|",
    ]
    units = {
        "border_crop": "uint8 [0-255]",
        "pad": "uint8 [0-255]",
        "resize": "uint8 [0-255]",
        "clahe": "uint8 [0-255]",
        "background_mask": "uint8 [0-255]",
        "normalize": "float32 tensor",
    }
    for stage, vals in summary["stage_summary"].items():
        lines.append(
            f"| `{stage}` | {units.get(stage, '')} | `{vals['mean_abs_diff']:.6f}` | `{vals['max_abs_diff']:.6f}` |"
        )

    lines.extend([
        "",
        "## Raw-Photo End-to-End Parity",
        f"- **Images:** `{summary['n_images']}`",
        f"- **Mean |Δ Tensor|:** `{summary['mean_abs_tensor_diff']:.6f}`",
        f"- **Max |Δ Tensor|:** `{summary['max_abs_tensor_diff']:.6f}`",
    ])
    if summary.get("mean_fp16_logit_diff") is not None:
        lines.append(f"- **Mean |Δ FP16 Logit|:** `{summary['mean_fp16_logit_diff']:.6f}`")
        lines.append(f"- **Max |Δ FP16 Logit|:** `{summary['max_fp16_logit_diff']:.6f}`")
    else:
        lines.append("- **FP16 Logit Diff:** `—` (no `--onnx` model provided)")

    lines.extend([
        "",
        "| Image | Raw HxW | Mean |Δ Tensor| | Max |Δ Tensor| | |Δ FP16 Logit| |",
        "|:---|:---:|---:|---:|---:|",
    ])
    for r in summary["per_image"]:
        ld = f"`{r['fp16_logit_diff']:.6f}`" if r["fp16_logit_diff"] is not None else "—"
        lines.append(
            f"| `{r['image']}` | `{r['raw_shape'][0]}x{r['raw_shape'][1]}` | "
            f"`{r['mean_abs_tensor_diff']:.6f}` | `{r['max_abs_tensor_diff']:.6f}` | {ld} |"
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

    raw_dir = pathlib.Path(args.raw_dir) if args.raw_dir else pathlib.Path(cfg.data.aptos) / "train_images"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw image directory not found: {raw_dir}. Pass --raw-dir explicitly.")

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = [p for p in sorted(raw_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts][: int(args.n)]
    if not files:
        raise RuntimeError(f"No image files found in {raw_dir}")

    imgs: list[np.ndarray] = []
    names: list[str] = []
    for p in files:
        with Image.open(p) as im:
            imgs.append(cap_longest_side_pil(im, max_side=int(args.max_decode_side)))
            names.append(p.name)

    onnx_p = pathlib.Path(args.onnx) if args.onnx else (pathlib.Path(cfg.output.checkpoints) / run_name / "onnx" / f"{run_name}_fp16.onnx")
    if not onnx_p.exists():
        onnx_p = None

    summary = compare_stage_by_stage(
        image_names=names,
        images_rgb=imgs,
        size=int(cfg.image.size),
        apply_clahe=bool(cfg.image.apply_clahe),
        clip_limit=float(cfg.image.clahe_clip_limit),
        tile_grid=tuple(int(x) for x in cfg.image.clahe_tile_grid),
        tol=10,
        mean=tuple(float(x) for x in cfg.image.mean),
        std=tuple(float(x) for x in cfg.image.std),
        onnx_path=onnx_p,
    )

    md = generate_preprocess_parity_markdown(run_name, summary)
    save_text_atomic(md, report_dir / "pwa_preprocess_parity.md")
    save_text_atomic(json.dumps({"run_name": run_name, **summary}, indent=2), report_dir / "pwa_preprocess_parity.json")
    print(f"✓ Saved preprocessing parity report: {report_dir / 'pwa_preprocess_parity.md'}")


if __name__ == "__main__":
    main()
