"""
tests/test_feature_probe.py
===========================
Unit & Python-vs-JS parity tests for the supervised `is-fundus` FundusFeatureProbe.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.eval.quality import FundusFeatureProbe


def test_fundus_feature_probe_fit_tune_and_200_image_js_parity() -> None:
    """Fit LogisticRegression(class_weight='balanced'), tune for <=1% val FRR, and verify 200-image Python-vs-JS parity."""
    rng = np.random.default_rng(42)

    # 1280-d synthetic pooled features: positives shifted on first dims, negatives shifted opposite
    pos_train = rng.normal(0.6, 0.5, size=(120, 1280))
    neg_train = rng.normal(-0.6, 0.5, size=(120, 1280))

    probe = FundusFeatureProbe(max_val_frr=0.01).fit(pos_train, neg_train, seed=42)
    assert probe.is_fitted
    assert probe.feature_dim == 1280

    pos_val = rng.normal(0.6, 0.5, size=(100, 1280))
    neg_val = rng.normal(-0.6, 0.5, size=(100, 1280))
    thr = probe.tune_threshold(pos_val, neg_val, max_val_frr=0.01)
    assert float(np.mean(probe.predict(pos_val))) <= 0.01 + 1e-12
    assert float(np.mean(probe.predict(neg_val))) >= 0.90
    assert 0.0 < thr < 1.0

    # Round-trip serialization
    restored = FundusFeatureProbe.from_dict(probe.to_dict())
    assert restored.is_fitted
    assert restored.threshold == pytest.approx(probe.threshold)

    # 200-image Python vs JS parity via scripts/js_retinal_runner.mjs
    feats_200_pooled = np.vstack([pos_val, neg_val])  # (200, 1280)
    feats_200_4d = np.broadcast_to(feats_200_pooled[:, :, None, None], (200, 1280, 2, 2)).astype(np.float32)

    py_probs = np.asarray(restored.predict_proba(feats_200_pooled), dtype=np.float64)
    py_rej = np.asarray(restored.predict(feats_200_pooled), dtype=bool)

    dummy_rgb = np.zeros((32, 32, 3), dtype=np.uint8).tobytes().hex()
    items = [
        {
            "rgb_hex": dummy_rgb,
            "feature_shape": [1, 1280, 2, 2],
            "features_f32_hex": np.ascontiguousarray(feats_200_4d[i : i + 1], dtype=np.float32).tobytes().hex(),
        }
        for i in range(200)
    ]
    payload = {
        "size": 32,
        "retinal_check": {"is_fitted": False, "bounds": {}},
        "feature_probe": restored.to_dict(),
        "items": items,
    }

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".json", prefix="basira_probe_parity_")
    os.close(tmp_fd)
    try:
        with open(tmp_name, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        proc = subprocess.run(
            ["node", str(_REPO_ROOT / "scripts" / "js_retinal_runner.mjs"), tmp_name],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        js_out = json.loads(proc.stdout)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)

    assert len(js_out) == 200
    js_probs = np.array([float(r["probe_prob"]) for r in js_out], dtype=np.float64)
    js_rej = np.array([bool(r["probe_rejected"]) for r in js_out], dtype=bool)

    assert float(np.max(np.abs(py_probs - js_probs))) < 1e-5
    assert int(np.sum(py_rej != js_rej)) == 0
