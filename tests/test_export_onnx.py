"""
tests/test_export_onnx.py
=========================
Phase 7 ONNX export, compression, and parity tests:
  - Opset 17, dynamic batching (batch=1 and batch=3), dual outputs (logit + last_features)
  - FP32, FP16, and static INT8 QDQ generation and size compression
  - Max absolute logit parity and feature-map parity vs PyTorch on CPU
  - End-to-end scripts/export_onnx.py generating export_report.md and model_card.json
    (including input size, mean/std, Platt slope/intercept, operating threshold,
    5% quality-gate thresholds, and preprocessing description).
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import load_config
from basira.data.cache import compute_cache_tag, write_manifest
from basira.eval.quality import QualityGate
from basira.models.export import (
    convert_onnx_fp32_to_fp16,
    export_model_to_onnx,
    quantize_onnx_static_qdq,
)


class _TinyFundusNet(nn.Module):
    """Lightweight deterministic CNN for fast CPU ONNX export & quantization parity tests."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
        self.act1 = nn.ReLU()
        self.conv_last = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.act2 = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.stem(x))
        x = self.act2(self.conv_last(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class TestONNXExportAndParity:
    def test_fp32_fp16_int8_opset17_dynamic_batch_and_parity(self, tmp_path):
        onnx = pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")

        torch.manual_seed(42)
        model = _TinyFundusNet().eval()

        fp32_path = tmp_path / "model_fp32.onnx"
        fp16_path = tmp_path / "model_fp16.onnx"
        int8_path = tmp_path / "model_int8.onnx"

        meta32 = export_model_to_onnx(
            model=model,
            output_path=fp32_path,
            input_size=(64, 64),
            opset_version=17,
            include_features=True,
            logit_output_name="logit",
            feature_output_name="last_features",
        )
        assert fp32_path.exists()
        assert meta32["last_feature_layer"] == "conv_last"
        assert meta32["feature_shape"] == [16, 16]

        loaded_onnx = onnx.load(str(fp32_path))
        opsets = {imp.domain: imp.version for imp in loaded_onnx.opset_import}
        assert opsets.get("", opsets.get("ai.onnx")) == 17

        convert_onnx_fp32_to_fp16(fp32_path, fp16_path, input_size=(64, 64))
        assert fp16_path.exists()

        rng = np.random.default_rng(7)
        calib_imgs = [rng.normal(0.0, 0.5, size=(3, 64, 64)).astype(np.float32) for _ in range(16)]
        quantize_onnx_static_qdq(fp32_path, int8_path, calibration_samples=calib_imgs, input_name="input")
        assert int8_path.exists()

        # Verify compressed sizes
        assert fp16_path.stat().st_size < fp32_path.stat().st_size

        # Parity + dynamic batching (batch=1 and batch=3)
        x_b1 = torch.randn(1, 3, 64, 64, dtype=torch.float32)
        x_b3 = torch.randn(3, 3, 64, 64, dtype=torch.float32)

        feat_ref: dict[str, torch.Tensor] = {}
        hook = model.conv_last.register_forward_hook(lambda _m, _i, o: feat_ref.__setitem__("f", o))
        with torch.no_grad():
            pt_logits_b3 = model(x_b3).numpy().reshape(-1)
            pt_feat_b3 = feat_ref["f"].numpy()
            pt_logits_b1 = model(x_b1).numpy().reshape(-1)
        hook.remove()

        for v_path, max_tol in [(fp32_path, 1e-4), (fp16_path, 5e-2), (int8_path, 0.5)]:
            sess = ort.InferenceSession(str(v_path), providers=["CPUExecutionProvider"])
            out_names = [o.name for o in sess.get_outputs()]
            assert out_names == ["logit", "last_features"]

            out1 = sess.run(None, {"input": x_b1.numpy()})
            assert out1[0].shape == (1, 1)
            assert out1[1].shape == (1, 32, 16, 16)

            out3 = sess.run(None, {"input": x_b3.numpy()})
            assert out3[0].shape == (3, 1)
            assert out3[1].shape == (3, 32, 16, 16)

            diff_b1 = float(np.max(np.abs(out1[0].reshape(-1) - pt_logits_b1)))
            diff_b3 = float(np.max(np.abs(out3[0].reshape(-1) - pt_logits_b3)))
            assert diff_b1 < max_tol, f"{v_path.name} batch=1 diff={diff_b1} >= {max_tol}"
            assert diff_b3 < max_tol, f"{v_path.name} batch=3 diff={diff_b3} >= {max_tol}"

            if v_path == fp32_path:
                feat_diff = float(np.max(np.abs(out3[1] - pt_feat_b3)))
                assert feat_diff < 1e-4

    def test_export_onnx_cli_end_to_end_report_and_model_card(self, tmp_path, monkeypatch):
        pytest.importorskip("onnx")
        pytest.importorskip("onnxruntime")

        import timm
        from scripts.export_onnx import main as export_onnx_main

        run_name = "b0_referable_augrobust_s42"
        cfg = load_config()
        cfg.output.cache_root = str(tmp_path / "cache")
        cfg.output.checkpoints = str(tmp_path / "checkpoints")
        cfg.output.reports = str(tmp_path / "reports")
        cfg.output.splits = str(tmp_path / "splits")
        cfg.image.size = 64

        ckpt_dir = pathlib.Path(cfg.output.checkpoints) / run_name
        report_dir = pathlib.Path(cfg.output.reports) / run_name
        quality_dir = report_dir / "quality"
        splits_dir = pathlib.Path(cfg.output.splits)
        ckpt_dir.mkdir(parents=True)
        quality_dir.mkdir(parents=True)
        splits_dir.mkdir(parents=True)

        # Save an efficientnet_b0 checkpoint matching config
        model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
        torch.save(
            {
                "model": "efficientnet_b0",
                "model_state_dict": model.state_dict(),
                "config": {"model": {"backbone": "efficientnet_b0"}, "image": {"size": 64, "apply_clahe": True}},
                "ablation": {"image_size": 64, "cache_tag": compute_cache_tag(cfg)},
            },
            ckpt_dir / "best.pt",
        )

        # Save calibration.json & 5% tier QualityGate
        with open(report_dir / "calibration.json", "w", encoding="utf-8") as f:
            json.dump(
                {"slope": 1.15, "intercept": -0.25, "operating_threshold": 0.31, "target_specificity": 0.90},
                f,
            )

        rng = np.random.default_rng(42)
        q_df = pd.DataFrame({
            "sharpness": rng.normal(100.0, 10.0, size=100),
            "noise_sigma": rng.uniform(0.5, 2.0, size=100),
            "contrast": rng.normal(40.0, 4.0, size=100),
            "retina_fill_fraction": rng.uniform(0.60, 0.70, size=100),
            "mean_brightness": rng.normal(120.0, 10.0, size=100),
        })
        gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(q_df)
        with open(quality_dir / "quality_gate.json", "w", encoding="utf-8") as f:
            json.dump(gate.to_dict(), f)

        # Populate synthetic cached images and val/test splits
        write_manifest({"eyepacs_train": 12, "eyepacs_test": 12}, cfg=cfg, merge=False)
        tag_dir = pathlib.Path(cfg.output.cache_root) / compute_cache_tag(cfg)
        val_rows, test_rows = [], []
        for i in range(12):
            val_img = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
            p_val = tag_dir / "eyepacs_train" / f"v_{i}_left.png"
            p_val.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(val_img).save(p_val)
            val_rows.append({"image_id": f"v_{i}_left.jpg", "source": "eyepacs_val", "grade": 2 if i >= 6 else 0})

            tst_img = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
            p_tst = tag_dir / "eyepacs_test" / f"t_{i}_left.png"
            p_tst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(tst_img).save(p_tst)
            test_rows.append({"image_id": f"t_{i}_left.jpg", "source": "eyepacs_test", "grade": 2 if i >= 6 else 0})

        pd.DataFrame(val_rows).to_csv(report_dir / "eyepacs_val_predictions.csv", index=False)
        pd.DataFrame(test_rows).to_csv(report_dir / "eyepacs_test_predictions.csv", index=False)

        monkeypatch.setattr("scripts.export_onnx.load_config", lambda: cfg)
        monkeypatch.setattr("scripts.export.sync_image_cfg_from_cache_tag", lambda c: c)

        export_onnx_main([
            "--run-name", run_name,
            "--calib-n", "8",
            "--test-sample-size", "10",
            "--batch-size", "4",
            "--int8-mode", "baseline",
        ])

        onnx_dir = ckpt_dir / "onnx"
        assert (onnx_dir / f"{run_name}_fp32.onnx").exists()
        assert (onnx_dir / f"{run_name}_fp16.onnx").exists()
        assert (onnx_dir / f"{run_name}_int8.onnx").exists()

        md_path = report_dir / "export_report.md"
        card_path = report_dir / "model_card.json"
        res_path = report_dir / "export_results.json"
        assert md_path.exists()
        assert card_path.exists()
        assert res_path.exists()

        md = md_path.read_text(encoding="utf-8")
        assert "`fp32`" in md and "`fp16`" in md and "`int8_qdq`" in md
        assert "Max |Δ Logit|" in md

        card = json.loads(card_path.read_text(encoding="utf-8"))
        assert card["run_name"] == run_name
        assert card["input"]["size"] == 64
        assert card["input"]["mean"] == [0.485, 0.456, 0.406]
        assert card["input"]["std"] == [0.229, 0.224, 0.225]
        assert card["calibration"]["slope"] == pytest.approx(1.15)
        assert card["calibration"]["intercept"] == pytest.approx(-0.25)
        assert card["calibration"]["operating_threshold"] == pytest.approx(0.31)
        assert card["quality_gate"]["tier"] == "reject_5%"
        assert card["quality_gate"]["composite_score_threshold"] == pytest.approx(gate.thresholds["reject_5%"])
        assert card["quality_gate"]["noise_sigma_threshold"] == pytest.approx(gate.noise_thresholds["reject_5%"])
        assert "Stage 1:" in card["preprocessing"]["description"]
        assert "Stage 2:" in card["preprocessing"]["description"]
        assert card["model"]["recommended_variant"] in ("fp16", "int8_qdq")
        assert card["model"]["recommended_file"] is not None
        assert card["model"]["app_model_path"] is not None

    def test_broken_int8_never_recommended_and_raises_if_forced(self):
        """A broken INT8 (AUC drop > 0.02) must never be recommended and must raise if forced."""
        from types import SimpleNamespace
        from basira.eval.calibration import PlattScaler
        from scripts.export_onnx import (
            build_model_card,
            select_recommended_model,
            validate_recommended_model,
        )

        variant_results = {
            "fp32": {
                "onnx_path": "checkpoints/run/onnx/run_fp32.onnx",
                "size_mb": 16.0,
                "eyepacs_val": {"auc": 0.9226, "auc_drop": 0.0, "sensitivity": 0.85, "specificity": 0.90},
                "eyepacs_test_5k": {"auc": 0.9180, "auc_drop": 0.0, "sensitivity": 0.84, "specificity": 0.90},
            },
            "fp16": {
                "onnx_path": "checkpoints/run/onnx/run_fp16.onnx",
                "size_mb": 8.1,
                "eyepacs_val": {"auc": 0.9225, "auc_drop": 0.0001, "sensitivity": 0.85, "specificity": 0.90},
                "eyepacs_test_5k": {"auc": 0.9179, "auc_drop": 0.0001, "sensitivity": 0.84, "specificity": 0.90},
            },
            "int8_qdq": {
                "onnx_path": "checkpoints/run/onnx/run_int8.onnx",
                "size_mb": 4.4,
                "eyepacs_val": {"auc": 0.6875, "auc_drop": 0.2351, "sensitivity": 0.40, "specificity": 0.85},
                "eyepacs_test_5k": {"auc": 0.6810, "auc_drop": 0.2370, "sensitivity": 0.39, "specificity": 0.85},
            },
        }

        rec = select_recommended_model(variant_results, max_auc_drop=0.02, target_max_size_mb=15.0)
        assert rec["variant"] == "fp16"
        assert rec["file"] == "run_fp16.onnx"
        assert rec["is_int8"] is False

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
        rng = np.random.default_rng(1)
        q_df = pd.DataFrame({
            "sharpness": rng.normal(100.0, 10.0, size=50),
            "noise_sigma": rng.uniform(0.5, 2.0, size=50),
            "contrast": rng.normal(40.0, 4.0, size=50),
            "retina_fill_fraction": rng.uniform(0.60, 0.70, size=50),
            "mean_brightness": rng.normal(120.0, 10.0, size=50),
        })
        gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(q_df)

        card = build_model_card(
            run_name="run",
            backbone="efficientnet_b0",
            cfg=cfg,
            last_feature_layer="conv_head",
            feature_shape=[1280, 8, 8],
            opset_version=17,
            variant_results=variant_results,
            scaler=scaler,
            operating_threshold=0.2785,
            target_specificity=0.90,
            gate=gate,
        )
        assert card["model"]["recommended_variant"] == "fp16"
        assert card["model"]["recommended_file"] == "run_fp16.onnx"

        # Forcing broken INT8 must fail validation and build_model_card
        broken_rec = {"variant": "int8_qdq", "file": "run_int8.onnx", "is_int8": True}
        with pytest.raises(ValueError, match="broken INT8"):
            validate_recommended_model(broken_rec, variant_results, max_auc_drop=0.02)
        with pytest.raises(ValueError, match="broken INT8"):
            build_model_card(
                run_name="run",
                backbone="efficientnet_b0",
                cfg=cfg,
                last_feature_layer="conv_head",
                feature_shape=[1280, 8, 8],
                opset_version=17,
                variant_results=variant_results,
                scaler=scaler,
                operating_threshold=0.2785,
                target_specificity=0.90,
                gate=gate,
                recommended=broken_rec,
            )

    def test_missing_gate_stats_fails_loudly_and_refresh_card(self, tmp_path, monkeypatch):
        """Missing gate stats must fail loudly; --refresh-card rewrites model_card.json from quality outputs."""
        from scripts.export_onnx import main as export_onnx_main

        run_name = "refresh_run"
        cfg = load_config()
        cfg.output.reports = str(tmp_path / "reports")
        cfg.output.checkpoints = str(tmp_path / "checkpoints")
        report_dir = pathlib.Path(cfg.output.reports) / run_name
        quality_dir = report_dir / "quality"
        quality_dir.mkdir(parents=True)

        with open(report_dir / "calibration.json", "w", encoding="utf-8") as f:
            json.dump({"slope": 1.05, "intercept": -0.1, "operating_threshold": 0.28, "target_specificity": 0.90}, f)

        export_payload = {
            "run_name": run_name,
            "backbone": "efficientnet_b0",
            "opset_version": 17,
            "input_size": 256,
            "last_feature_layer": "conv_head",
            "feature_shape": [1280, 8, 8],
            "targets": {"target_max_size_mb": 15.0, "target_max_auc_drop": 0.02},
            "variants": {
                "fp16": {
                    "onnx_path": f"{run_name}_fp16.onnx",
                    "size_mb": 8.1,
                    "eyepacs_val": {"auc": 0.92, "auc_drop": 0.0001},
                    "eyepacs_test_5k": {"auc": 0.91, "auc_drop": 0.0001},
                }
            },
        }
        with open(report_dir / "export_results.json", "w", encoding="utf-8") as f:
            json.dump(export_payload, f)

        monkeypatch.setattr("scripts.export_onnx.load_config", lambda: cfg)

        # 1. Missing quality_gate.json / eyepacs_val_quality.csv must fail loudly (no nulls)
        with pytest.raises(RuntimeError, match="Missing fitted QualityGate"):
            export_onnx_main(["--run-name", run_name, "--refresh-card"])

        # 2. Populate eyepacs_val_quality.csv and refresh model_card.json without checkpoint/ONNX
        rng = np.random.default_rng(7)
        q_df = pd.DataFrame({
            "sharpness": rng.normal(120.0, 12.0, size=60),
            "noise_sigma": rng.uniform(0.5, 2.5, size=60),
            "contrast": rng.normal(42.0, 4.0, size=60),
            "retina_fill_fraction": rng.uniform(0.58, 0.72, size=60),
            "mean_brightness": rng.normal(115.0, 8.0, size=60),
            "rg_ratio": rng.uniform(1.4, 2.0, size=60),
            "rb_ratio": rng.uniform(2.2, 3.4, size=60),
            "corner_black_fraction": np.ones(60),
        })
        q_df.to_csv(quality_dir / "eyepacs_val_quality.csv", index=False)

        export_onnx_main(["--run-name", run_name, "--refresh-card"])
        card = json.loads((report_dir / "model_card.json").read_text(encoding="utf-8"))
        qg = card["quality_gate"]
        assert qg["composite_score_threshold"] is not None
        assert qg["noise_sigma_threshold"] is not None
        for key in ("sharpness", "brightness", "contrast", "fill_fraction", "colour_cast", "noise_sigma"):
            assert key in qg["checks"]
            assert "direction" in qg["checks"][key]
        assert card["retinal_check"]["is_fitted"] is True

    def test_identify_sensitive_nodes_and_quantization_modes(self, tmp_path):
        """Verify sensitive-node detection, Percentile/Entropy/QOperator, and dynamic weights export."""
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        from basira.models.export import (
            identify_sensitive_nodes_for_int8,
            quantize_onnx_dynamic_weights,
        )

        torch.manual_seed(42)
        model = _TinyFundusNet().eval()
        fp32_path = tmp_path / "model_fp32.onnx"
        export_model_to_onnx(
            model=model,
            output_path=fp32_path,
            input_size=(64, 64),
            opset_version=17,
            include_features=True,
            logit_output_name="logit",
            feature_output_name="last_features",
        )

        excluded = identify_sensitive_nodes_for_int8(fp32_path)
        assert isinstance(excluded, list) and len(excluded) >= 1

        rng = np.random.default_rng(11)
        calib_imgs = [rng.normal(0.0, 0.5, size=(3, 64, 64)).astype(np.float32) for _ in range(12)]
        probe = np.zeros((1, 3, 64, 64), dtype=np.float32)

        for tag, kwargs in [
            ("pct", {"calibrate_method": "Percentile", "percentile": 99.99}),
            ("ent", {"calibrate_method": "Entropy"}),
            ("excl", {"calibrate_method": "Percentile", "nodes_to_exclude": excluded}),
            ("qop", {"calibrate_method": "Percentile", "quant_format": "QOperator"}),
        ]:
            out_p = tmp_path / f"model_{tag}.onnx"
            meta = quantize_onnx_static_qdq(
                fp32_path=fp32_path,
                int8_path=out_p,
                calibration_samples=calib_imgs,
                input_name="input",
                **kwargs,
            )
            assert out_p.exists() and meta["actual_onnx_size_bytes"] > 0
            sess = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
            out = sess.run(None, {"input": probe})
            assert out[0].shape == (1, 1)

        dyn_p = tmp_path / "model_dyn.onnx"
        dyn_meta = quantize_onnx_dynamic_weights(fp32_path, dyn_p, input_size=(64, 64))
        assert dyn_p.exists() and dyn_meta["actual_onnx_size_bytes"] > 0
        sess_dyn = ort.InferenceSession(str(dyn_p), providers=["CPUExecutionProvider"])
        assert sess_dyn.run(None, {"input": probe})[0].shape == (1, 1)
