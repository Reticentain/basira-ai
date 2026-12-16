"""
scripts/check_pwa_retinal_parity.py
===================================
Python-vs-JS parity check for the two-stage RetinalImageCheck (Stage 1 colour/geometry
+ Stage 2 Mahalanobis FeatureOODDetector) on:
  - 350 cached fundus images (200 eyepacs_val + 50 aptos_deduped + 50 messidor2_test + 50 idrid_test)
  - Optional non-fundus images in --images-dir

Writes `reports/<run-name>/pwa_retinal_parity.md`.

Usage:
    python scripts/check_pwa_retinal_parity.py --run-name b0_referable_augrobust_s42 --images-dir /path/to/non_retinal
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
from basira.data.preprocess import crop_and_enhance
from basira.eval.inference import find_split_file
from basira.eval.quality import (
    FeatureOODDetector,
    RetinalImageCheck,
    compute_image_quality_metrics,
)


def save_text_atomic(content: str, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Python vs JS parity check for two-stage RetinalImageCheck + FeatureOODDetector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-name", type=str, default="b0_referable_augrobust_s42", help="Run name.")
    parser.add_argument("--onnx", type=str, default=None, help="ONNX model path (for last_features).")
    parser.add_argument("--images-dir", type=str, default=None, help="Optional folder of non-fundus images.")
    parser.add_argument("--val-n", type=int, default=200)
    parser.add_argument("--other-n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-dir", type=str, default=None)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    return parser.parse_args(argv)


def run_js_retinal_batch(
    images_rgb: list[np.ndarray],
    features_4d: Optional[np.ndarray],
    retinal_cfg: dict[str, Any],
    size: int = 256,
) -> list[dict[str, Any]]:
    runner_path = _REPO_ROOT / "scripts" / "js_retinal_runner.mjs"
    items = []
    for i, img in enumerate(images_rgb):
        rec: dict[str, Any] = {
            "rgb_hex": np.ascontiguousarray(img, dtype=np.uint8).tobytes().hex(),
        }
        if features_4d is not None:
            f_i = np.ascontiguousarray(features_4d[i : i + 1], dtype=np.float32)
            rec["feature_shape"] = list(f_i.shape)
            rec["features_f32_hex"] = f_i.tobytes().hex()
        items.append(rec)

    payload = {"size": int(size), "retinal_check": retinal_cfg, "items": items}
    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".json", prefix="basira_ret_parity_")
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


def compare_retinal_parity(
    source_name: str,
    images_rgb: list[np.ndarray],
    features_4d: Optional[np.ndarray],
    retinal_check: RetinalImageCheck,
    feature_ood: Optional[FeatureOODDetector],
    retinal_cfg: dict[str, Any],
    size: int = 256,
) -> dict[str, Any]:
    if not images_rgb:
        return {
            "source": source_name,
            "n": 0,
            "s1_disagreements": 0,
            "s2_disagreements": 0,
            "combined_disagreements": 0,
            "mean_abs_dist_diff": 0.0,
        }

    py_s1 = []
    py_s2 = []
    py_dists = []
    for i, img in enumerate(images_rgb):
        qm = compute_image_quality_metrics(img)
        py_s1.append(bool(retinal_check.check_single(qm)["rejected"]))
        if feature_ood is not None and feature_ood.is_fitted and features_4d is not None:
            r2 = feature_ood.check_single(features_4d[i])
            py_s2.append(bool(r2["rejected"]))
            py_dists.append(float(r2["distance"]))
        else:
            py_s2.append(False)

    js_res = run_js_retinal_batch(images_rgb, features_4d, retinal_cfg=retinal_cfg, size=size)
    js_s1 = [bool(r["s1_rejected"]) for r in js_res]
    js_s2 = [bool(r["s2_rejected"]) for r in js_res]
    js_dists = [float(r["s2_distance"]) for r in js_res if r["s2_distance"] is not None]

    s1_dis = sum(a != b for a, b in zip(py_s1, js_s1))
    s2_dis = sum(a != b for a, b in zip(py_s2, js_s2))
    comb_dis = sum((a1 or a2) != (b1 or b2) for a1, a2, b1, b2 in zip(py_s1, py_s2, js_s1, js_s2))
    mean_dist_diff = (
        float(np.mean(np.abs(np.array(py_dists) - np.array(js_dists))))
        if py_dists and len(py_dists) == len(js_dists)
        else 0.0
    )

    return {
        "source": source_name,
        "n": len(images_rgb),
        "s1_disagreements": int(s1_dis),
        "s2_disagreements": int(s2_dis),
        "combined_disagreements": int(comb_dis),
        "mean_abs_dist_diff": mean_dist_diff,
    }


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.set:
        apply_overrides(cfg, args.set)
    sync_image_cfg_from_cache_tag(cfg)

    run_name = args.run_name.strip()
    report_dir = pathlib.Path(args.report_dir) if args.report_dir else pathlib.Path(cfg.output.reports) / run_name
    card_path = report_dir / "model_card.json"
    with open(card_path, "r", encoding="utf-8") as f:
        card = json.load(f)

    rc_dict = card["retinal_check"]
    retinal_check = RetinalImageCheck.from_dict(rc_dict)
    feature_ood = FeatureOODDetector.from_dict(rc_dict.get("feature_ood") or {})

    onnx_candidates = [
        pathlib.Path(args.onnx) if args.onnx else None,
        pathlib.Path(cfg.output.checkpoints) / run_name / "onnx" / f"{run_name}_fp16.onnx",
        _REPO_ROOT / "app" / "model" / f"{run_name}_fp16.onnx",
    ]
    onnx_path = next((c for c in onnx_candidates if c is not None and c.exists()), None)

    sess = None
    in_name = None
    if onnx_path is not None:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

    size = int(cfg.image.size)
    mean_arr = np.asarray(cfg.image.mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std_arr = np.asarray(cfg.image.std, dtype=np.float32).reshape(1, 3, 1, 1)

    def _run_feats(imgs: list[np.ndarray]) -> Optional[np.ndarray]:
        if sess is None or not imgs:
            return None
        feats_all = []
        for s in range(0, len(imgs), 64):
            batch = np.stack(imgs[s : s + 64], axis=0).astype(np.float32) / 255.0
            batch = (np.transpose(batch, (0, 3, 1, 2)) - mean_arr) / std_arr
            _, f_out = sess.run(None, {in_name: batch})
            feats_all.append(np.asarray(f_out, dtype=np.float32))
        return np.concatenate(feats_all, axis=0)

    specs = [
        ("eyepacs_val", "eyepacs_val.csv", int(args.val_n)),
        ("aptos_deduped", "aptos_deduped.csv", int(args.other_n)),
        ("messidor2_test", "messidor2_test.csv", int(args.other_n)),
        ("idrid_test", "idrid_test.csv", int(args.other_n)),
    ]

    rows_out = []
    for ds_name, split_csv, n_target in specs:
        df = read_split_csv(find_split_file(split_csv, cfg))
        if len(df) > n_target:
            df = df.sample(n=n_target, random_state=args.seed).reset_index(drop=True)
        imgs = []
        for _, row in df.iterrows():
            cp = cache_path(resolve_cache_source(str(row.get("source", ds_name))), str(row["image_id"]).strip(), cfg)
            if cp.exists():
                with Image.open(cp) as im:
                    imgs.append(np.array(im.convert("RGB"), dtype=np.uint8))
        feats = _run_feats(imgs)
        rows_out.append(compare_retinal_parity(ds_name, imgs, feats, retinal_check, feature_ood, rc_dict, size=size))

    if args.images_dir:
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
        folder_imgs = []
        for p in sorted(pathlib.Path(args.images_dir).iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                with Image.open(p) as im:
                    raw = np.array(im.convert("RGB"), dtype=np.uint8)
                folder_imgs.append(
                    crop_and_enhance(
                        raw,
                        target_size=size,
                        apply_clahe=bool(cfg.image.apply_clahe),
                        clahe_clip_limit=float(cfg.image.clahe_clip_limit),
                        clahe_tile_grid=tuple(int(x) for x in cfg.image.clahe_tile_grid),
                    )
                )
        feats = _run_feats(folder_imgs)
        rows_out.append(compare_retinal_parity("images_dir", folder_imgs, feats, retinal_check, feature_ood, rc_dict, size=size))

    lines = [
        f"# Basira AI — Two-Stage RetinalCheck Python vs JS Parity (`{run_name}`)",
        "",
        "| Source | N | S1 Disagreements | S2 OOD Disagreements | Combined Disagreements | Mean |Δ Mahalanobis Dist| |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    for r in rows_out:
        lines.append(
            f"| `{r['source']}` | `{r['n']}` | `{r['s1_disagreements']}` | `{r['s2_disagreements']}` | "
            f"`{r['combined_disagreements']}` | `{r['mean_abs_dist_diff']:.6f}` |"
        )
    out_md = report_dir / "pwa_retinal_parity.md"
    save_text_atomic("\n".join(lines) + "\n", out_md)
    print(f"✓ Saved two-stage RetinalCheck parity report: {out_md}")


if __name__ == "__main__":
    main()
