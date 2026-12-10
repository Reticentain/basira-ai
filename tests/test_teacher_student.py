"""
tests/test_teacher_student.py
============================
Unit tests for teacher/student track support and backward-compatible defaults:
  1. Default config produces exact prior training settings (no channels_last, no accum,
     no OOM fallback, no distillation, same efficientnet_b0 default and run name).
  2. Generic timm backbones (efficientnet_b0/b2/b3, mobilenetv3_large_100, convnext_tiny)
     and generic pre-pool spatial feature layer discovery in Grad-CAM and ONNX export.
  3. Opt-in channels_last, gradient accumulation (effective batch 32), CUDA OOM micro-batch
     fallback, and checkpoint resumption.
  4. build_cache.py --size 512 cache tag and resolution.
  5. Offline teacher logits generation (make_teacher_logits.py) and student distillation loss
     formula with student-specific cache/augmentations and eyepacs_val-only selection.
  6. aggregate_ablations.py extended metadata columns (backbone, input size, distill, params,
     ONNX-estimated size).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.data.cache import compute_cache_tag, sync_image_cfg_from_cache_tag, write_manifest
from basira.data.dataset import CachedFundusDataset
from basira.data.preprocess import crop_and_enhance
from basira.models.backbone import (
    SUPPORTED_BACKBONES,
    build_timm_model,
    count_parameters,
    estimate_onnx_size_bytes,
    estimate_onnx_size_mb,
    find_last_feature_layer,
    resolve_timm_backbone_name,
)


class TestDefaultConfigPreservesPriorBehavior:
    def test_default_config_matches_exact_prior_training_settings(self):
        """Confirm every new teacher/student option defaults to prior baseline behavior."""
        from scripts.train import parse_args, resolve_run_name, resolve_training_settings

        cfg = load_config()
        args = parse_args([])
        settings = resolve_training_settings(cfg, cli_overrides=args.set)

        # Memory / speed / distill options must all be OFF by default
        assert settings["channels_last"] is False
        assert settings["accum_steps"] == 1
        assert settings["oom_fallback"] is False
        assert settings["effective_batch_size"] == 32
        assert settings["micro_batch_size"] == 32
        assert settings["distill_enabled"] is False
        assert settings["distill_logits"] is None

        # Same backbone, pretrained, cache, and run-name defaults
        assert args.model == "efficientnet_b0"
        assert resolve_timm_backbone_name(args.model) == "efficientnet_b0"
        assert cfg.model.backbone == "efficientnet_b0"
        assert bool(cfg.model.pretrained) is True
        assert int(cfg.image.size) == 256
        assert bool(cfg.image.apply_clahe) is True
        assert compute_cache_tag(cfg) == "v2_s256_crop1_clahe1_clip2.0_grid8x8"
        assert (
            resolve_run_name(args.model, args.task, int(cfg.seeds.global_seed), cfg, args.sources)
            == "efficientnet_b0_referable_seed42"
        )


class TestBackbonesGradCAMAndExport:
    @pytest.mark.parametrize("backbone", list(SUPPORTED_BACKBONES))
    def test_supported_backbones_build_and_pick_spatial_feature_layer(self, backbone: str):
        """All 5 target timm backbones must build and yield a >1x1 spatial last feature layer."""
        from scripts.gradcam import GradCAM, select_target_layer

        model = build_timm_model(backbone, pretrained=False, num_classes=1)
        model.eval()
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 1)

        mod, name, shape = find_last_feature_layer(model, input_size=(256, 256))
        assert isinstance(mod, nn.Module)
        assert isinstance(name, str) and len(name) > 0
        # Crucially skips post-pool 1x1 conv_head (e.g. on mobilenetv3_large_100)
        assert shape[0] > 1 and shape[1] > 1, f"{backbone} picked non-spatial feature layer {name} {shape}"

        gc_mod, gc_name, gc_shape = select_target_layer(model, layer_spec=None, input_size=(256, 256))
        assert gc_mod is mod
        assert gc_name == name
        assert gc_shape == shape

        # Verify Grad-CAM forward+backward works generically on the picked layer
        gcam = GradCAM(model, input_size=(256, 256))
        cam = gcam.generate(x)
        gcam.remove_hooks()
        assert cam.shape == (256, 256)

    def test_onnx_export_generic_feature_layer_and_size_estimates(self, tmp_path):
        from basira.models.export import export_model_to_onnx

        class TinyConvNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 8, 3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(8, 16, 3, stride=2, padding=1),
                    nn.ReLU(),
                )
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.fc = nn.Linear(16, 1)

            def forward(self, x):
                x = self.features(x)
                x = self.pool(x).flatten(1)
                return self.fc(x)

        m = TinyConvNet()
        out_onnx = tmp_path / "tiny.onnx"
        meta = export_model_to_onnx(m, out_onnx, input_size=(64, 64), include_features=True)
        assert out_onnx.exists()
        assert meta["last_feature_layer"] == "features.2"
        assert meta["feature_shape"] == [16, 16]
        assert meta["parameter_count"] == count_parameters(m)
        assert meta["estimated_onnx_size_bytes"] == count_parameters(m) * 4
        assert math.isclose(meta["estimated_onnx_size_mb"], estimate_onnx_size_mb(m), rel_tol=1e-6)


class TestMemoryAccumOOMAnd512Cache:
    def test_opt_in_channels_last_accum_steps_and_oom_fallback_settings(self):
        from scripts.train import is_cuda_oom, resolve_training_settings

        cfg = load_config()
        overrides = [
            "train.channels_last=true",
            "train.accum_steps=4",
            "train.oom_fallback=true",
        ]
        apply_overrides(cfg, overrides)
        s = resolve_training_settings(cfg, cli_overrides=overrides)
        assert s["channels_last"] is True
        assert s["accum_steps"] == 4
        assert s["micro_batch_size"] == 8  # effective batch stays 32 (8 * 4)
        assert s["effective_batch_size"] == 32
        assert s["oom_fallback"] is True

        assert is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")) is True
        assert is_cuda_oom(ValueError("unrelated error")) is False

    def test_gradient_accumulation_step_count_and_channels_last_cpu(self):
        from scripts.train import train_one_epoch
        from torch.utils.data import DataLoader, TensorDataset

        model = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 1),
        ).to(memory_format=torch.channels_last)

        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        step_calls = {"n": 0}
        orig_step = opt.step

        def counting_step(*args, **kwargs):
            step_calls["n"] += 1
            return orig_step(*args, **kwargs)

        opt.step = counting_step  # type: ignore[method-assign]
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        criterion = nn.BCEWithLogitsLoss()

        ds = TensorDataset(torch.randn(16, 3, 32, 32), torch.randint(0, 2, (16,)).float())
        loader = DataLoader(ds, batch_size=4, shuffle=False)  # 4 micro-batches

        avg_loss, _, _ = train_one_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            optimizer=opt,
            scaler=scaler,
            device=torch.device("cpu"),
            use_amp=False,
            task="referable",
            accum_steps=4,
            channels_last=True,
        )
        assert np.isfinite(avg_loss)
        # 4 micro-batches with accum_steps=4 -> exactly 1 optimizer step!
        assert step_calls["n"] == 1

    def test_build_cache_512_tag_and_output_shape(self):
        from scripts.build_cache import build_cache_config, parse_args

        cfg_512 = build_cache_config(parse_args(["--size", "512"]))
        assert int(cfg_512.image.size) == 512
        assert compute_cache_tag(cfg_512) == "v2_s512_crop1_clahe1_clip2.0_grid8x8"

        canvas = np.zeros((600, 700, 3), dtype=np.uint8)
        yy, xx = np.ogrid[:600, :700]
        circle = ((yy - 300) ** 2 + (xx - 350) ** 2) <= (240 ** 2)
        canvas[circle] = [170, 90, 40]
        out = crop_and_enhance(canvas, target_size=512, apply_clahe=True)
        assert out.shape == (512, 512, 3)
        assert np.all(out[0, 0] == 0)


class TestOfflineDistillationAndAblationAggregation:
    def test_distillation_loss_exact_formula(self):
        from scripts.train import compute_distillation_loss

        student_logits = torch.tensor([1.2, -0.7, 2.5, -1.8], dtype=torch.float32)
        hard_targets = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        teacher_logits = torch.tensor([2.4, -1.5, 3.0, -2.2], dtype=torch.float32)
        pos_weight = torch.tensor([2.5], dtype=torch.float32)
        hard_crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        alpha = 0.4
        T = 2.5
        loss = compute_distillation_loss(
            student_logits, hard_targets, teacher_logits, hard_crit, alpha=alpha, temperature=T
        )

        expected_hard = hard_crit(student_logits, hard_targets)
        expected_kd = F.binary_cross_entropy_with_logits(
            student_logits / T, torch.sigmoid(teacher_logits / T)
        ) * (T ** 2)
        expected = (1.0 - alpha) * expected_hard + alpha * expected_kd
        assert torch.allclose(loss, expected, atol=1e-6)

    def test_make_teacher_logits_save_load_and_student_dataset_alignment(self, tmp_path):
        from scripts.make_teacher_logits import configure_teacher_cache, save_teacher_logits_atomic
        from scripts.train import load_teacher_logits_map

        # 1. Auto-configure teacher cache at 384 from teacher checkpoint metadata
        cfg_t = load_config()
        fake_ckpt = {"ablation": {"cache_tag": "v2_s384_crop1_clahe1_clip2.0_grid8x8"}}
        configure_teacher_cache(cfg_t, fake_ckpt)
        assert int(cfg_t.image.size) == 384
        assert compute_cache_tag(cfg_t) == "v2_s384_crop1_clahe1_clip2.0_grid8x8"

        # 2. Save logits atomically for two-source training keyed by image_id
        df_logits = pd.DataFrame([
            {"image_id": "1_left.jpg", "source": "eyepacs_train", "grade": 2, "teacher_logit": 1.75},
            {"image_id": "a01.png", "source": "aptos", "grade": 0, "teacher_logit": -2.10},
        ])
        out_csv = tmp_path / "teacher_logits.csv"
        save_teacher_logits_atomic(df_logits, out_csv)
        assert out_csv.exists()

        loaded_map = load_teacher_logits_map(out_csv)
        assert loaded_map["1_left.jpg"] == pytest.approx(1.75)
        assert loaded_map["a01.png"] == pytest.approx(-2.10)

        # 3. Student uses its OWN 256 cache and augmentations, receiving aligned teacher logits
        cfg_s = load_config()
        cfg_s.output.cache_root = str(tmp_path / "cache")
        write_manifest({"eyepacs_train": 1, "aptos": 1}, cfg=cfg_s, merge=False)

        img_256 = np.full((256, 256, 3), 120, dtype=np.uint8)
        for src_sub, stem in [("eyepacs_train", "1_left"), ("aptos", "a01")]:
            p = pathlib.Path(cfg_s.output.cache_root) / compute_cache_tag(cfg_s) / src_sub / f"{stem}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img_256).save(p)

        df_train = pd.DataFrame([
            {"image_id": "1_left.jpg", "source": "eyepacs_train", "grade": 2},
            {"image_id": "a01.png", "source": "aptos", "grade": 0},
        ])
        ds_student = CachedFundusDataset(df_train, cfg=cfg_s, train=True, task="referable", teacher_logits=loaded_map)
        t0, y0, tl0 = ds_student[0]
        t1, y1, tl1 = ds_student[1]
        assert t0.shape == (3, 256, 256)
        assert y0.item() == 1.0 and tl0.item() == pytest.approx(1.75)
        assert y1.item() == 0.0 and tl1.item() == pytest.approx(-2.10)

        # Val dataset does NOT use teacher logits (returns 2-tuple)
        ds_val = CachedFundusDataset(df_train.iloc[:1], cfg=cfg_s, train=False, task="referable")
        item_val = ds_val[0]
        assert len(item_val) == 2

    def test_aggregate_ablations_includes_backbone_size_distill_params_and_onnx_size(self, tmp_path):
        from scripts.aggregate_ablations import main as agg_main

        reports_root = tmp_path / "reports"
        out_dir = reports_root / "ablations"

        run_teacher = {
            "backbone": "convnext_tiny",
            "input_size": 384,
            "parameter_count": 27820129,
            "distill": {"enabled": False, "alpha": 0.5, "T": 2.0},
            "operating_threshold": 0.31,
            "datasets": {
                "eyepacs_val": {"auc": {"val": 0.9600}, "sensitivity": {"val": 0.8900}, "specificity": {"val": 0.9000}},
                "eyepacs_test": {"auc": {"val": 0.9580}, "sensitivity": {"val": 0.8850}, "specificity": {"val": 0.9010}},
            },
        }
        run_student = {
            "backbone": "mobilenetv3_large_100",
            "input_size": 256,
            "parameter_count": 4203313,
            "distill": {"enabled": True, "alpha": 0.5, "T": 2.0},
            "operating_threshold": 0.28,
            "datasets": {
                "eyepacs_val": {"auc": {"val": 0.9510}, "sensitivity": {"val": 0.8700}, "specificity": {"val": 0.9000}},
                "eyepacs_test": {"auc": {"val": 0.9490}, "sensitivity": {"val": 0.8650}, "specificity": {"val": 0.8980}},
            },
        }

        for rname, payload in [("teacher_cnxt", run_teacher), ("student_kd", run_student)]:
            rdir = reports_root / rname
            rdir.mkdir(parents=True)
            with open(rdir / "results.json", "w", encoding="utf-8") as f:
                json.dump(payload, f)

        agg_main([
            "--runs", "teacher_cnxt", "student_kd",
            "--reports-root", str(reports_root),
            "--output-dir", str(out_dir),
        ])

        md = (out_dir / "ablations_table.md").read_text(encoding="utf-8")
        assert "Backbone" in md
        assert "Input Size" in md
        assert "Distill" in md
        assert "Params" in md
        assert "Est. ONNX Size (MB)" in md
        assert "convnext_tiny" in md
        assert "mobilenetv3_large_100" in md
        assert "384x384" in md
        assert "on (a=0.5, T=2.0)" in md

        with open(out_dir / "ablations_results.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["rows"][0]["estimated_onnx_size_bytes"] == 27820129 * 4
        assert data["rows"][1]["estimated_onnx_size_bytes"] == 4203313 * 4
        df_csv = pd.read_csv(out_dir / "ablations_table.csv")
        assert list(df_csv["backbone"]) == ["convnext_tiny", "mobilenetv3_large_100"]
