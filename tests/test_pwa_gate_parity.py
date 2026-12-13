"""
tests/test_pwa_gate_parity.py
=============================
Unit tests for Python vs PWA JS 5% Quality Gate parity (`scripts/check_pwa_gate_parity.py`).
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.eval.quality import QualityGate, compute_image_quality_metrics
from scripts.check_pwa_gate_parity import (
    compare_python_vs_js_gate,
    generate_gate_parity_markdown,
    load_gate_for_parity,
)


def _make_fundus(size: int = 256, seed: int = 0, noise_std: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    c = size // 2
    mask = (xx - c) ** 2 + (yy - c) ** 2 <= int(size * 0.44) ** 2
    r = 175 + 10 * np.sin(xx * 0.08) + rng.normal(0, noise_std, (size, size))
    g = 95 + 8 * np.cos(yy * 0.08) + rng.normal(0, noise_std, (size, size))
    b = 50 + 5 * np.sin((xx + yy) * 0.05) + rng.normal(0, noise_std, (size, size))
    img[..., 0] = np.where(mask, np.clip(r, 0, 255), 0).astype(np.uint8)
    img[..., 1] = np.where(mask, np.clip(g, 0, 255), 0).astype(np.uint8)
    img[..., 2] = np.where(mask, np.clip(b, 0, 255), 0).astype(np.uint8)
    return img


def test_python_vs_js_gate_parity_on_synthetic_256(tmp_path: pathlib.Path) -> None:
    """Python quality.py and JS quality_gate.js must agree on composite score, noise_sigma, and reject/accept."""
    val_imgs = [_make_fundus(256, seed=i, noise_std=2.0) for i in range(12)]
    val_df = pd.DataFrame([compute_image_quality_metrics(im) for im in val_imgs])
    gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(val_df)

    report_dir = tmp_path / "reports" / "test_run"
    (report_dir / "quality").mkdir(parents=True)
    with open(report_dir / "quality" / "quality_gate.json", "w", encoding="utf-8") as f:
        json.dump(gate.to_dict(), f)

    loaded_gate, gate_cfg = load_gate_for_parity(report_dir, run_name="test_run")

    test_imgs = val_imgs[:4] + [_make_fundus(256, seed=100 + i, noise_std=25.0) for i in range(4)]
    res = compare_python_vs_js_gate("synthetic_256", test_imgs, loaded_gate, gate_cfg, size=256)

    assert res["n_images"] == 8
    assert res["mean_abs_diff_composite"] < 1e-4
    assert res["mean_abs_diff_noise_sigma"] < 1e-4
    assert res["n_disagreements"] == 0
    assert res["disagreement_pct"] == 0.0

    md = generate_gate_parity_markdown("test_run", gate_cfg, [res])
    assert "PWA 5% Quality Gate Parity" in md
    assert "`synthetic_256`" in md
    assert "`0.00%`" in md
