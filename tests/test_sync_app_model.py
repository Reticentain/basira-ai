"""
tests/test_sync_app_model.py
============================
Tests for scripts/sync_app_model.py and app/model/model_card.json integrity.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.sync_app_model import sync_app_model, validate_model_card_for_app


def _valid_card(rec_variant: str = "fp16", rec_file: str = "b0_referable_augrobust_s42_fp16.onnx") -> dict:
    return {
        "run_name": "b0_referable_augrobust_s42",
        "model": {
            "backbone": "efficientnet_b0",
            "recommended_variant": rec_variant,
            "recommended_file": rec_file,
            "app_model_path": f"model/{rec_file}",
            "artifacts": {
                rec_variant: {"path": f"/missing/path/{rec_file}"},
            },
        },
        "input": {"size": 256, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "calibration": {
            "slope": 0.9693633098855509,
            "intercept": -1.0714424121232053,
            "operating_threshold": 0.23311969421952483,
        },
        "quality_gate": {
            "tier": "reject_5%",
            "composite_score_threshold": -4.613165864501124,
            "noise_sigma_threshold": 3.459405177518759,
            "stats": {
                "sharp_mean": 5.0,
                "sharp_std": 0.5,
                "contrast_mean": 40.0,
                "contrast_std": 4.0,
                "fill_mean": 0.65,
                "fill_std": 0.05,
                "bright_median": 115.0,
                "bright_std": 10.0,
            },
        },
        "retinal_check": {
            "is_fitted": True,
            "bounds": {"fill_min": 0.25, "fill_max": 0.94, "rg_min": 1.02, "rg_max": 3.0, "rb_min": 1.05, "rb_max": 5.0, "min_brightness": 10.0, "min_corner_black": 0.4},
            "feature_ood": {
                "is_fitted": True,
                "threshold": 12.5,
                "reg_eps": 1e-4,
                "mean": [0.0, 0.0],
                "pca_components": [[1.0, 0.0], [0.0, 1.0]],
                "eigenvalues": [1.0, 0.5],
            },
        },
    }


def test_sync_app_model_fails_on_defaults_or_missing_gate() -> None:
    bad_cal = _valid_card()
    bad_cal["calibration"] = {"slope": 1.0, "intercept": 0.0, "operating_threshold": 0.2785}
    with pytest.raises(RuntimeError, match="placeholder calibration defaults"):
        validate_model_card_for_app(bad_cal)

    bad_gate = _valid_card()
    bad_gate["quality_gate"]["composite_score_threshold"] = None
    with pytest.raises(RuntimeError, match="composite_score_threshold"):
        validate_model_card_for_app(bad_gate)

    bad_stats = _valid_card()
    bad_stats["quality_gate"]["stats"] = {}
    with pytest.raises(RuntimeError, match="quality_gate.stats"):
        validate_model_card_for_app(bad_stats)

    bad_ood = _valid_card()
    bad_ood["retinal_check"]["feature_ood"] = {"is_fitted": False}
    with pytest.raises(RuntimeError, match="feature_ood"):
        validate_model_card_for_app(bad_ood)


def test_sync_app_model_copies_card_and_onnx_and_matches_source(tmp_path: pathlib.Path) -> None:
    report_dir = tmp_path / "reports" / "b0_referable_augrobust_s42"
    onnx_dir = tmp_path / "checkpoints" / "b0_referable_augrobust_s42" / "onnx"
    app_model_dir = tmp_path / "app" / "model"
    report_dir.mkdir(parents=True)
    onnx_dir.mkdir(parents=True)

    rec_file = "b0_referable_augrobust_s42_fp16.onnx"
    fake_bytes = b"ONNX" + b"\x00" * (1024 * 1024 + 32)
    (onnx_dir / rec_file).write_bytes(fake_bytes)
    src_card = _valid_card("fp16", rec_file)
    (report_dir / "model_card.json").write_text(json.dumps(src_card, indent=2), encoding="utf-8")

    res = sync_app_model(report_dir=report_dir, onnx_dir=onnx_dir, app_model_dir=app_model_dir)
    assert (app_model_dir / rec_file).read_bytes() == fake_bytes
    synced_card = json.loads((app_model_dir / "model_card.json").read_text(encoding="utf-8"))
    assert synced_card == src_card
    assert res["recommended_variant"] == "fp16"


def test_sync_app_model_rejects_tiny_onnx(tmp_path: pathlib.Path) -> None:
    report_dir = tmp_path / "reports" / "b0_referable_augrobust_s42"
    onnx_dir = tmp_path / "checkpoints" / "b0_referable_augrobust_s42" / "onnx"
    app_model_dir = tmp_path / "app" / "model"
    report_dir.mkdir(parents=True)
    onnx_dir.mkdir(parents=True)

    rec_file = "b0_referable_augrobust_s42_fp16.onnx"
    (onnx_dir / rec_file).write_bytes(b"ok")  # 2-byte stub
    (report_dir / "model_card.json").write_text(json.dumps(_valid_card("fp16", rec_file)), encoding="utf-8")

    with pytest.raises(RuntimeError, match="smaller than 1 MB"):
        sync_app_model(report_dir=report_dir, onnx_dir=onnx_dir, app_model_dir=app_model_dir)


def test_app_model_onnx_files_valid_and_gt_1mb() -> None:
    onnx_files = sorted((_REPO_ROOT / "app" / "model").glob("*.onnx"))
    assert len(onnx_files) >= 1, "Expected at least one .onnx file in app/model/"
    for p in onnx_files:
        assert p.stat().st_size > 1024 * 1024, f"{p.name} is <= 1 MB ({p.stat().st_size} bytes)"

    onnx = pytest.importorskip("onnx", reason="onnx package not installed; skipping ONNX protobuf parse check")
    for p in onnx_files:
        model = onnx.load(str(p))
        assert len(model.graph.node) > 0, f"{p.name} has empty ONNX graph"


def test_repo_app_model_card_has_real_calibration_and_matches_source_if_present() -> None:
    app_card = json.loads((_REPO_ROOT / "app" / "model" / "model_card.json").read_text(encoding="utf-8"))
    cal = app_card["calibration"]
    assert cal["slope"] == pytest.approx(0.9693633098855509)
    assert cal["intercept"] == pytest.approx(-1.0714424121232053)
    assert cal["operating_threshold"] == pytest.approx(0.23311969421952483)

    src_path = _REPO_ROOT / "reports" / app_card["run_name"] / "model_card.json"
    if src_path.is_file():
        src_card = json.loads(src_path.read_text(encoding="utf-8"))
        assert app_card == src_card
