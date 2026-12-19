"""
scripts/train_feature_probe.py
==============================
Train and evaluate a supervised "is-fundus" linear probe (LogisticRegression with
class_weight='balanced') on the pooled 1280-d `last_features` from the deployed
fp16 ONNX model:
  - Train positives : stratified sample of eyepacs_train (NEVER val/test)
  - Train negatives : Food101 train + STL-10 train
  - Threshold tuning: eyepacs_val + held-out Food101/STL-10 test negatives so
                      eyepacs_val false-reject rate <= 1.0%
  - External/OOD eval (never used for tuning):
      * Fundus FRR on eyepacs_val, eyepacs_test, aptos_deduped, messidor2_test, idrid_test
      * Unseen negatives from datasets NOT in training (CIFAR-100, Caltech101)
      * User's held-out folder (--images-dir) of phone photos (screens, documents, objects)
    with Wilson 95% CIs.

Saves:
  - reports/<run>/quality/feature_probe.json
  - reports/<run>/feature_probe_eval.md

Usage:
    python scripts/train_feature_probe.py --run-name b0_referable_augrobust_s42 --images-dir /path/to/photos --cache-features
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
from basira.eval.metrics import wilson_score_interval
from basira.eval.quality import FundusFeatureProbe
from scripts.test_non_retinal import (
    extract_pooled_features_onnx,
    extract_split_pooled_features_onnx,
    load_folder_images,
    stratified_subsample_indices,
)


def save_text_atomic(content: str, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train & evaluate supervised LogisticRegression is-fundus probe on pooled ONNX last_features.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-name", type=str, default="b0_referable_augrobust_s42", help="Run name.")
    parser.add_argument("--onnx", type=str, default=None, help="Deployed fp16 ONNX model path.")
    parser.add_argument("--images-dir", type=str, default=None, help="Held-out folder of phone photos (screens/docs/objects).")
    parser.add_argument("--train-pos-n", type=int, default=4000, help="Stratified EyePACS train positive sample size.")
    parser.add_argument("--train-neg-per-ds", type=int, default=2000, help="Negative samples per training dataset (Food101, STL-10 train).")
    parser.add_argument("--tune-neg-per-ds", type=int, default=500, help="Held-out negative samples per dataset (Food101, STL-10 test) for threshold tuning.")
    parser.add_argument("--eval-neg-per-ds", type=int, default=500, help="Unseen OOD samples per dataset (CIFAR-100, Caltech101).")
    parser.add_argument("--max-eval-per-split", type=int, default=5000, help="Stratified subsample cap for fundus eval splits (eyepacs_val always full).")
    parser.add_argument("--max-val-frr", type=float, default=0.01, help="Target max false-reject rate on eyepacs_val.")
    parser.add_argument("--ood-cache-dir", type=str, default="/tmp/basira_public_ood", help="Cache directory for torchvision datasets.")
    parser.add_argument("--cache-features", action="store_true", help="Cache/reload pooled features under reports/<run>/quality/.")
    parser.add_argument("--log-every-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-dir", type=str, default=None)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    return parser.parse_args(argv)


def _load_tv_split_images(
    dataset_key: str,
    split: str,
    n_samples: int,
    cfg: Any,
    seed: int,
    cache_root: str,
) -> list[np.ndarray]:
    """Load and Stage-1 preprocess natural images from torchvision without login."""
    if n_samples <= 0:
        return []
    try:
        from torchvision import datasets as tv_datasets
    except Exception as exc:
        print(f"[WARN] torchvision unavailable ({exc}); skipping {dataset_key}/{split}.")
        return []

    root_p = pathlib.Path(cache_root)
    root_p.mkdir(parents=True, exist_ok=True)
    ds = None
    try:
        k = dataset_key.lower()
        if k == "food101":
            ds = tv_datasets.Food101(root=str(root_p), split=split, download=True)
        elif k == "stl10":
            ds = tv_datasets.STL10(root=str(root_p), split=split, download=True)
        elif k == "cifar100":
            ds = tv_datasets.CIFAR100(root=str(root_p), train=(split == "train"), download=True)
        elif k == "caltech101":
            ds = tv_datasets.Caltech101(root=str(root_p), download=True)
        elif k == "oxfordiiitpet":
            ds = tv_datasets.OxfordIIITPet(root=str(root_p), split=split, download=True)
    except Exception as exc:
        print(f"[WARN] Could not load {dataset_key} ({split}): {exc}")
        return []

    if ds is None or len(ds) == 0:
        return []

    rng = np.random.default_rng(seed)
    k_take = min(int(n_samples), len(ds))
    indices = rng.choice(len(ds), size=k_take, replace=False)

    size = int(cfg.image.size)
    apply_clahe = bool(cfg.image.apply_clahe)
    clip = float(cfg.image.clahe_clip_limit)
    grid = tuple(int(x) for x in cfg.image.clahe_tile_grid)

    out: list[np.ndarray] = []
    for idx in indices:
        img_pil, _ = ds[int(idx)]
        if not isinstance(img_pil, Image.Image):
            img_pil = Image.fromarray(np.asarray(img_pil))
        arr = np.array(img_pil.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)
        out.append(
            crop_and_enhance(
                arr,
                target_size=size,
                apply_clahe=apply_clahe,
                clahe_clip_limit=clip,
                clahe_tile_grid=grid,
                tol=10,
            )
        )
    return out


def _eval_rate_row(name: str, rejected_mask: np.ndarray, kind: str) -> dict[str, Any]:
    n = int(len(rejected_mask))
    k = int(np.sum(rejected_mask))
    rate = float(k / n) if n > 0 else 0.0
    lo, hi = wilson_score_interval(k, n, confidence=0.95) if n > 0 else (0.0, 0.0)
    return {
        "name": name,
        "kind": kind,
        "n": n,
        "rejected": k,
        "rate": rate,
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def generate_probe_eval_markdown(
    run_name: str,
    probe: FundusFeatureProbe,
    train_pos_n: int,
    train_neg_n: int,
    tune_neg_n: int,
    fundus_rows: list[dict[str, Any]],
    neg_rows: list[dict[str, Any]],
) -> str:
    """Format feature_probe_eval.md with Wilson 95% CIs and honest assessment."""
    lines = [
        f"# Basira AI — Supervised `is-fundus` Feature Probe (`{run_name}`)",
        "",
        "## Training & Tuning Protocol",
        f"- **Classifier:** `sklearn.linear_model.LogisticRegression(class_weight='balanced')` on 1280-d global-average-pooled `last_features` from the deployed fp16 ONNX model.",
        f"- **Train Positives:** `{train_pos_n:,}` stratified `eyepacs_train` images (no val/test).",
        f"- **Train Negatives:** `{train_neg_n:,}` images from `Food101 (train)` + `STL-10 (train)`.",
        f"- **Threshold Tuning:** Tuned on all `eyepacs_val` + `{tune_neg_n:,}` held-out `Food101/STL-10 (test)` images for `eyepacs_val` FRR <= `{probe.max_val_frr * 100:.1f}%` -> `threshold = {probe.threshold:.6f}`.",
        "- **Strictly Held-Out External / Unseen Sets:** `APTOS`, `Messidor-2`, `IDRiD`, `CIFAR-100`, `Caltech101`, and `--images-dir` were NOT used in training or threshold tuning.",
        "",
        "## (a) Real Fundus False-Reject Rate (Lower is Better)",
        "",
        "| Dataset | N | Rejected | False-Reject Rate | Wilson 95% CI |",
        "|:---|---:|---:|---:|:---:|",
    ]
    for r in fundus_rows:
        ci_s = f"[{r['ci_low']*100:.2f}%, {r['ci_high']*100:.2f}%]"
        lines.append(f"| `{r['name']}` | `{r['n']:,}` | `{r['rejected']:,}` | `{r['rate']*100:.2f}%` | {ci_s} |")

    lines.extend([
        "",
        "## (b) Unseen Non-Fundus Rejection Rate (Higher is Better)",
        "",
        "| Non-Fundus Source | N | Rejected | Rejection Rate | Wilson 95% CI |",
        "|:---|---:|---:|---:|:---:|",
    ])
    for r in neg_rows:
        ci_s = f"[{r['ci_low']*100:.2f}%, {r['ci_high']*100:.2f}%]"
        lines.append(f"| `{r['name']}` | `{r['n']:,}` | `{r['rejected']:,}` | `{r['rate']*100:.2f}%` | {ci_s} |")

    low_sources = [r for r in neg_rows if r["n"] > 0 and r["rate"] < 0.80]
    lines.extend(["", "## Honest Assessment"])
    if low_sources:
        desc = ", ".join(f"`{r['name']}` ({r['rate']*100:.1f}%)" for r in low_sources)
        lines.append(
            f"- **Caveat:** Rejection on unseen negative source(s) {desc} is below 80% at the `<= {probe.max_val_frr*100:.1f}%` `eyepacs_val` FRR operating point. A linear probe on a DR-trained backbone shares representations with domain-shifted photos (especially screens/documents or warm circular objects), so it should be treated as an extra safety layer alongside Stage-1 colour/geometry checks and the 5% Quality Gate rather than a guaranteed OOD filter."
        )
    else:
        lines.append(
            "- All evaluated unseen non-fundus sources achieved >= 80% rejection while keeping `eyepacs_val` FRR <= 1%."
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

    onnx_candidates = [
        pathlib.Path(args.onnx) if args.onnx else None,
        _REPO_ROOT / "app" / "model" / f"{run_name}_fp16.onnx",
        pathlib.Path(cfg.output.checkpoints) / run_name / "onnx" / f"{run_name}_fp16.onnx",
    ]
    onnx_path = next((c for c in onnx_candidates if c is not None and c.exists()), None)
    if onnx_path is None:
        raise FileNotFoundError("Deployed fp16 ONNX model not found. Pass --onnx explicitly.")

    mean = tuple(float(x) for x in cfg.image.mean)
    std = tuple(float(x) for x in cfg.image.std)

    # 1. Extract train positives from stratified sample of eyepacs_train ONLY
    df_train = read_split_csv(find_split_file("eyepacs_train.csv", cfg))
    train_idx = stratified_subsample_indices(df_train, args.train_pos_n, seed=args.seed)
    pos_train = extract_split_pooled_features_onnx(
        onnx_path, "eyepacs_train", "eyepacs_train.csv", report_dir, cfg,
        indices=train_idx, cache_features=bool(args.cache_features), log_every_batches=int(args.log_every_batches),
    )
    if pos_train is None or len(pos_train) == 0:
        raise RuntimeError("No cached eyepacs_train images found.")

    # 2. Extract train negatives from Food101 train + STL-10 train
    neg_train_imgs = (
        _load_tv_split_images("food101", "train", args.train_neg_per_ds, cfg, args.seed, args.ood_cache_dir)
        + _load_tv_split_images("stl10", "train", args.train_neg_per_ds, cfg, args.seed + 1, args.ood_cache_dir)
    )
    if not neg_train_imgs:
        raise RuntimeError("Could not load Food101/STL-10 train negatives.")
    _, neg_train = extract_pooled_features_onnx(
        onnx_path, neg_train_imgs, mean=mean, std=std, label="neg_train(food101+stl10)",
        log_every_batches=int(args.log_every_batches),
    )

    # 3. Fit LogisticRegression(class_weight='balanced')
    probe = FundusFeatureProbe(max_val_frr=float(args.max_val_frr)).fit(pos_train, neg_train, seed=int(args.seed))

    # 4. Tune threshold on ALL eyepacs_val + held-out Food101/STL-10 test negatives
    pos_val = extract_split_pooled_features_onnx(
        onnx_path, "eyepacs_val", "eyepacs_val.csv", report_dir, cfg,
        indices=None, cache_features=bool(args.cache_features), log_every_batches=int(args.log_every_batches),
    )
    if pos_val is None or len(pos_val) == 0:
        raise RuntimeError("No cached eyepacs_val images found for threshold tuning.")

    neg_tune_imgs = (
        _load_tv_split_images("food101", "test", args.tune_neg_per_ds, cfg, args.seed + 2, args.ood_cache_dir)
        + _load_tv_split_images("stl10", "test", args.tune_neg_per_ds, cfg, args.seed + 3, args.ood_cache_dir)
    )
    neg_tune = None
    if neg_tune_imgs:
        _, neg_tune = extract_pooled_features_onnx(
            onnx_path, neg_tune_imgs, mean=mean, std=std, label="neg_tune(food101+stl10_test)",
            log_every_batches=int(args.log_every_batches),
        )
    probe.tune_threshold(pos_val, neg_tune, max_val_frr=float(args.max_val_frr))

    probe_path = report_dir / "quality" / "feature_probe.json"
    save_text_atomic(json.dumps(probe.to_dict(), indent=2), probe_path)
    print(f"✓ Saved supervised feature probe: {probe_path} (threshold={probe.threshold:.6f})")

    # 5. Evaluate fundus FRR (eyepacs_val, eyepacs_test, aptos_deduped, messidor2_test, idrid_test)
    fundus_rows = [_eval_rate_row("eyepacs_val", probe.predict(pos_val), "fundus")]
    for ds_name, split_csv in [
        ("eyepacs_test", "eyepacs_test.csv"),
        ("aptos_deduped", "aptos_deduped.csv"),
        ("messidor2_test", "messidor2_test.csv"),
        ("idrid_test", "idrid_test.csv"),
    ]:
        try:
            df_s = read_split_csv(find_split_file(split_csv, cfg))
        except FileNotFoundError:
            continue
        sub_idx = stratified_subsample_indices(df_s, args.max_eval_per_split, seed=args.seed)
        feats = extract_split_pooled_features_onnx(
            onnx_path, ds_name, split_csv, report_dir, cfg,
            indices=sub_idx if len(sub_idx) < len(df_s) else None,
            cache_features=bool(args.cache_features),
            log_every_batches=int(args.log_every_batches),
        )
        if feats is not None and len(feats) > 0:
            fundus_rows.append(_eval_rate_row(ds_name, probe.predict(feats), "fundus"))

    # 6. Evaluate unseen negatives (CIFAR-100, Caltech101/OxfordIIITPet, and --images-dir)
    neg_rows: list[dict[str, Any]] = []
    for ds_key, split_name in [("cifar100", "test"), ("caltech101", "test")]:
        imgs_ood = _load_tv_split_images(ds_key, split_name, args.eval_neg_per_ds, cfg, args.seed + 10, args.ood_cache_dir)
        if not imgs_ood and ds_key == "caltech101":
            ds_key = "oxfordiiitpet"
            imgs_ood = _load_tv_split_images(ds_key, "test", args.eval_neg_per_ds, cfg, args.seed + 10, args.ood_cache_dir)
        if imgs_ood:
            _, feats_ood = extract_pooled_features_onnx(
                onnx_path, imgs_ood, mean=mean, std=std, label=f"unseen_{ds_key}",
                log_every_batches=int(args.log_every_batches),
            )
            neg_rows.append(_eval_rate_row(ds_key, probe.predict(feats_ood), "unseen_public_ood"))

    if args.images_dir:
        folder_items = load_folder_images(pathlib.Path(args.images_dir))
        if folder_items:
            size = int(cfg.image.size)
            folder_prep = [
                crop_and_enhance(
                    raw,
                    target_size=size,
                    apply_clahe=bool(cfg.image.apply_clahe),
                    clahe_clip_limit=float(cfg.image.clahe_clip_limit),
                    clahe_tile_grid=tuple(int(x) for x in cfg.image.clahe_tile_grid),
                )
                for _n, _s, raw in folder_items
            ]
            _, feats_folder = extract_pooled_features_onnx(
                onnx_path, folder_prep, mean=mean, std=std, label="phone_images_dir",
                log_every_batches=int(args.log_every_batches),
            )
            neg_rows.append(_eval_rate_row("images_dir (phone photos)", probe.predict(feats_folder), "held_out_folder"))

    md = generate_probe_eval_markdown(
        run_name=run_name,
        probe=probe,
        train_pos_n=len(pos_train),
        train_neg_n=len(neg_train),
        tune_neg_n=len(neg_tune) if neg_tune is not None else 0,
        fundus_rows=fundus_rows,
        neg_rows=neg_rows,
    )
    out_md = report_dir / "feature_probe_eval.md"
    save_text_atomic(md, out_md)
    print(f"✓ Saved feature probe evaluation report: {out_md}")
    print(md)


if __name__ == "__main__":
    main()
