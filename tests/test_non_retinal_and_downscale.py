"""
tests/test_non_retinal_and_downscale.py
=======================================
Unit tests for:
  1. RetinalImageCheck (fitted strictly on eyepacs_val) and scripts/test_non_retinal.py (TC-04).
  2. build_model_card including retinal_check in scripts/export_onnx.py.
  3. scripts/benchmark_onnx_cpu.py helpers (variant discovery, latency stats, markdown).
"""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd

from basira.data.preprocess import crop_and_enhance
from basira.eval.calibration import PlattScaler
from basira.eval.quality import QualityGate, RetinalImageCheck, compute_image_quality_metrics
from scripts.benchmark_onnx_cpu import (
    discover_onnx_variants,
    format_latency_markdown,
    parse_args as parse_bench_args,
    summarize_latencies_ms,
)
from scripts.export_onnx import build_model_card
from scripts.test_non_retinal import (
    evaluate_fundus_datasets_retinal_check,
    evaluate_non_retinal_items,
    fit_retinal_check_with_external_guard,
    generate_non_retinal_markdown,
    generate_synthetic_non_retinal_images,
)


def _make_synthetic_fundus_rgb(size: int = 256, seed: int = 0) -> np.ndarray:
    """Create a realistic-ish synthetic circular fundus image with reddish interior and dark corners."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    cy, cx = size // 2, size // 2
    radius = int(size * 0.44)
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2

    # Warm orange-red fundus disc with mild spatial texture
    base_r = 175 + 10 * np.sin(xx * 0.08) + rng.normal(0, 3, (size, size))
    base_g = 95 + 8 * np.cos(yy * 0.08) + rng.normal(0, 2, (size, size))
    base_b = 50 + 5 * np.sin((xx + yy) * 0.05) + rng.normal(0, 2, (size, size))

    img[..., 0] = np.where(mask, np.clip(base_r, 0, 255), 0).astype(np.uint8)
    img[..., 1] = np.where(mask, np.clip(base_g, 0, 255), 0).astype(np.uint8)
    img[..., 2] = np.where(mask, np.clip(base_b, 0, 255), 0).astype(np.uint8)
    return img


def test_retinal_image_check_and_non_retinal_pipeline() -> None:
    """RetinalImageCheck fitted on eyepacs_val accepts fundus discs and rejects synthetic non-retinal images."""
    val_rows = [
        compute_image_quality_metrics(_make_synthetic_fundus_rgb(256, seed=i))
        for i in range(10)
    ]
    df_val = pd.DataFrame(val_rows)

    gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(df_val)
    retinal_check = RetinalImageCheck().fit(df_val)

    # Clean synthetic fundus must pass RetinalImageCheck
    val_rej = retinal_check.predict(df_val)
    assert float(np.mean(val_rej)) == 0.0

    # Round-trip serialization
    restored = RetinalImageCheck.from_dict(retinal_check.to_dict())
    assert restored.is_fitted
    assert restored.bounds == retinal_check.bounds

    # Evaluate the 5 synthetic non-retinal images
    cfg = SimpleNamespace(
        image=SimpleNamespace(
            size=256,
            apply_clahe=True,
            clahe_clip_limit=2.0,
            clahe_tile_grid=[8, 8],
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    )
    items = generate_synthetic_non_retinal_images(size=256, seed=42)
    records = evaluate_non_retinal_items(
        items=items,
        gate=gate,
        retinal_check=retinal_check,
        cfg=cfg,
        model=None,
        scaler=None,
        device=None,
    )
    assert len(records) == 5
    assert all(r["retinal_check_rejected"] for r in records)
    assert all(not r["accepted"] for r in records)

    # Evaluate fundus datasets & external >2% relaxation strictly on eyepacs_val
    df_ext_strict = df_val.copy()
    df_ext_strict["corner_black_fraction"] = 0.55  # triggers corners rule under relax_level=0
    dataset_dfs = {"eyepacs_val": df_val, "aptos_deduped": df_ext_strict}
    final_rc, final_rows, _base_rc, base_rows, was_relaxed = fit_retinal_check_with_external_guard(
        df_val, dataset_dfs, max_external_frr=0.02
    )
    assert was_relaxed is True
    assert final_rc.relax_level >= 1
    assert final_rows[1]["frr"] == 0.0
    assert base_rows[1]["rule_counts"]["corners"] == len(df_ext_strict)

    md = generate_non_retinal_markdown(
        run_name="test_run",
        val_false_reject_rate=0.0,
        val_n=len(df_val),
        records=records,
        retinal_check=final_rc,
        fundus_rows=final_rows,
        baseline_fundus_rows=base_rows,
        was_relaxed=was_relaxed,
        max_eval_per_split=5000,
        eval_seed=42,
    )
    assert "(a) Real Fundus False-Reject Rate" in md
    assert "--max-eval-per-split 5000" in md
    assert "Wilson 95% CI" in md
    assert "(b) Non-Retinal Test Set Rejection Rate" in md
    assert "(c) Bound Selection & Provenance" in md
    assert "Trade-off:" in md
    assert "Not a retinal image" in md
    assert "synthetic_random_noise" in md
    assert "synthetic_text_image" in md


def test_non_retinal_subsample_and_cli_flags() -> None:
    from scripts.test_non_retinal import parse_args as parse_nr_args, stratified_subsample_indices

    args = parse_nr_args(["--max-eval-per-split", "5000", "--cache-features", "--log-every-batches", "5"])
    assert args.max_eval_per_split == 5000
    assert args.cache_features is True
    assert args.log_every_batches == 5

    df = pd.DataFrame({"image_id": [f"i_{i}" for i in range(40)], "grade": [0] * 30 + [2] * 10})
    idx_all = stratified_subsample_indices(df, None, seed=42)
    assert len(idx_all) == 40
    idx_sub = stratified_subsample_indices(df, 20, seed=42)
    assert len(idx_sub) == 20
    # Stratified preserves 25% positive rate -> 5 positives out of 20
    assert int((df.iloc[idx_sub]["grade"].values >= 2).sum()) == 5


def test_build_model_card_includes_retinal_check() -> None:
    """build_model_card serializes RetinalImageCheck thresholds alongside QualityGate."""
    val_rows = [
        compute_image_quality_metrics(crop_and_enhance(_make_synthetic_fundus_rgb(256, seed=i), target_size=256))
        for i in range(6)
    ]
    df_val = pd.DataFrame(val_rows)
    gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(df_val)
    retinal_check = RetinalImageCheck().fit(df_val)

    cfg = SimpleNamespace(
        image=SimpleNamespace(
            size=256,
            channels=3,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            apply_border_crop=True,
            apply_clahe=True,
            clahe_clip_limit=2.0,
            clahe_tile_grid=[8, 8],
        )
    )
    scaler = PlattScaler(slope=1.0, intercept=0.0)
    scaler.is_fitted = True

    card = build_model_card(
        run_name="test_run",
        backbone="efficientnet_b0",
        cfg=cfg,
        last_feature_layer="conv_head",
        feature_shape=[1280, 8, 8],
        opset_version=17,
        variant_results={},
        scaler=scaler,
        operating_threshold=0.2785,
        target_specificity=0.90,
        gate=gate,
        retinal_check=retinal_check,
    )
    assert "retinal_check" in card
    assert card["retinal_check"]["is_fitted"] is True
    assert card["retinal_check"]["message"] == "Not a retinal image"
    assert "rg_min" in card["retinal_check"]["bounds"]


def test_benchmark_onnx_cpu_helpers(tmp_path: pathlib.Path) -> None:
    """benchmark_onnx_cpu helpers discover variants, compute percentiles, and format markdown."""
    args = parse_bench_args(["--run-name", "my_run", "--threads", "1", "4"])
    assert args.run_name == "my_run"
    assert args.threads == [1, 4]

    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "my_run_fp32.onnx").write_bytes(b"fp32")
    (onnx_dir / "my_run_int8.onnx").write_bytes(b"int8")

    found = discover_onnx_variants(onnx_dir, "my_run")
    assert found["fp32"] == onnx_dir / "my_run_fp32.onnx"
    assert found["fp16"] is None
    assert found["int8"] == onnx_dir / "my_run_int8.onnx"

    stats = summarize_latencies_ms([10.0, 20.0, 30.0, 40.0, 50.0])
    assert abs(stats["median_ms"] - 30.0) < 1e-6
    assert stats["p95_ms"] >= 45.0

    md = format_latency_markdown(
        "my_run",
        256,
        [
            {"variant": "fp32", "threads": 1, "median_ms": 12.34, "p95_ms": 15.67, "mean_ms": 12.5, "status": "ok"},
            {"variant": "fp16", "threads": 4, "status": "missing"},
        ],
    )
    assert "| `fp32` | `1` | `12.34` | `15.67`" in md
    assert "| `fp16` | `4` | — | — | — | `missing` |" in md
