"""
tests/test_feature_ood.py
=========================
Unit tests for Stage-2 FeatureOODDetector (Python + JS parity) and sync_app_model validation.
"""

from __future__ import annotations

import numpy as np
import pytest

from basira.eval.quality import FeatureOODDetector
from scripts.check_pwa_retinal_parity import run_js_retinal_batch


def test_feature_ood_detector_fit_score_and_js_parity() -> None:
    rng = np.random.default_rng(42)
    # 120 in-domain (eyepacs_val) feature maps (1280, 8, 8) lying near a low-dim manifold
    basis = rng.normal(0.0, 1.0, size=(20, 1280))
    coeffs = rng.normal(0.0, 1.0, size=(120, 20))
    pooled_val = coeffs @ basis + rng.normal(0.0, 0.05, size=(120, 1280))

    det = FeatureOODDetector(n_components=64, reg_eps=1e-4, percentile=99.5).fit(pooled_val)
    assert det.is_fitted
    assert det.target_in_domain_frr == pytest.approx(0.005)

    # In-domain sample passes; far OOD sample rejects
    in_feat = np.broadcast_to(pooled_val[0][:, None, None], (1280, 8, 8)).copy()
    ood_vec = np.ones(1280, dtype=np.float64) * 5.0
    ood_feat = np.broadcast_to(ood_vec[:, None, None], (1280, 8, 8)).copy()

    assert det.check_single(in_feat)["rejected"] is False
    assert det.check_single(ood_feat)["rejected"] is True

    # Round-trip & Python vs JS parity via js_retinal_runner.mjs
    restored = FeatureOODDetector.from_dict(det.to_dict())
    assert restored.is_fitted
    assert restored.threshold == pytest.approx(det.threshold)

    dummy_img = np.zeros((256, 256, 3), dtype=np.uint8)
    rc_cfg = {"is_fitted": False, "bounds": {}, "feature_ood": det.to_dict()}
    feats_4d = np.stack([in_feat, ood_feat], axis=0).astype(np.float32)
    js_res = run_js_retinal_batch([dummy_img, dummy_img], feats_4d, retinal_cfg=rc_cfg, size=256)

    assert js_res[0]["s2_rejected"] is False
    assert js_res[1]["s2_rejected"] is True
    assert abs(js_res[0]["s2_distance"] - det.check_single(in_feat)["distance"]) < 1e-2
    assert abs(js_res[1]["s2_distance"] - det.check_single(ood_feat)["distance"]) < 1e-2
