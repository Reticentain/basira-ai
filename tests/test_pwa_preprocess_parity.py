"""
tests/test_pwa_preprocess_parity.py
===================================
Unit tests for stage-by-stage and raw-photo Python vs PWA JS preprocessing parity
(`scripts/check_pwa_preprocess_parity.py`).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.check_pwa_preprocess_parity import (
    compare_stage_by_stage,
    generate_preprocess_parity_markdown,
)


def _make_raw_fundus(h: int = 300, w: int = 400, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    radius = int(min(h, w) * 0.42)
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2

    r = 175 + 12 * np.sin(xx * 0.08) + rng.normal(0, 2, (h, w))
    g = 95 + 10 * np.cos(yy * 0.08) + rng.normal(0, 2, (h, w))
    b = 50 + 6 * np.sin((xx + yy) * 0.05) + rng.normal(0, 2, (h, w))

    img[..., 0] = np.where(mask, np.clip(r, 0, 255), 0).astype(np.uint8)
    img[..., 1] = np.where(mask, np.clip(g, 0, 255), 0).astype(np.uint8)
    img[..., 2] = np.where(mask, np.clip(b, 0, 255), 0).astype(np.uint8)
    return img


def test_stage_by_stage_and_raw_preprocess_parity() -> None:
    """Verify stage-by-stage and end-to-end Python vs JS parity on raw 400x300 fundus images."""
    imgs = [_make_raw_fundus(300, 400, seed=i) for i in range(4)]
    names = [f"raw_{i}.png" for i in range(4)]

    summary = compare_stage_by_stage(
        image_names=names,
        images_rgb=imgs,
        size=256,
        apply_clahe=True,
        clip_limit=2.0,
        tile_grid=(8, 8),
        tol=10,
    )

    assert summary["n_images"] == 4
    for r in summary["per_image"]:
        print(
            f"[{r['image']}] py_crop={r['py_crop_box']} js_crop={r['js_crop_box']} "
            f"py_shape={r['py_cropped_shape']} js_shape={r['js_cropped_shape']} "
            f"pad={r['py_padded_shape']} diffs={r['stage_diffs']}"
        )

    for stage in ("border_crop", "pad", "resize", "clahe", "background_mask", "normalize"):
        assert stage in summary["stage_summary"]
        assert summary["stage_summary"][stage]["mean_abs_diff"] < 1e-3

    assert summary["mean_abs_tensor_diff"] < 1e-3

    md = generate_preprocess_parity_markdown("test_run", summary)
    assert "Stage-by-Stage Breakdown" in md
    assert "`border_crop`" in md
    assert "`clahe`" in md
    assert "`raw_0.png`" in md
