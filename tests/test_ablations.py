"""
tests/test_ablations.py
=======================
Unit tests for Phase 7 ablation support:
  1. build_cache.py & cache.py options: 384x384 and CLAHE off produce distinct cache tags,
     manifests, and Drive zip directories without touching existing caches.
  2. train.py & dataset.py: cache tag selection via --set, train.aug.colour=on,
     train.aug.robust=on (shapes, train-only behavior, background mask stays zero).
  3. Two-source training (--sources eyepacs_train aptos_train): source mixing,
     leakage guards, val selection strictly on eyepacs_val, and ablation run naming.
  4. aggregate_ablations.py: single comparison table across val + all test datasets.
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
from PIL import Image

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.data.augmentations import (
    MaskPreservingColorJitter,
    RandomColourCast,
    RandomRobustAugment,
    apply_colour_cast,
    apply_robust_augment,
    get_aug_flags,
)
from basira.data.cache import (
    cache_dir,
    cache_path,
    compute_cache_tag,
    sync_image_cfg_from_cache_tag,
    validate_cache_manifest,
    write_manifest,
)
from basira.data.dataset import CachedFundusDataset
from basira.data.preprocess import crop_and_enhance


def _make_fundus_circle(size: int = 256, radius: int = 90) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic RGB fundus disc with zeroed external background."""
    yy, xx = np.ogrid[:size, :size]
    c = size // 2
    mask = ((xx - c) ** 2 + (yy - c) ** 2) <= (radius ** 2)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[mask] = [170, 95, 45]
    # Add inner lesion/vessel detail
    img[c - 10 : c + 10, c - 10 : c + 10] = [220, 200, 120]
    img[~mask] = 0
    return img, mask


class TestBuildCacheAblationOptions:
    def test_cache_tags_for_384_and_no_clahe(self):
        from scripts.build_cache import build_cache_config, parse_args

        cfg_default = build_cache_config(parse_args([]))
        assert compute_cache_tag(cfg_default) == "v2_s256_crop1_clahe1_clip2.0_grid8x8"

        cfg_384 = build_cache_config(parse_args(["--size", "384"]))
        assert cfg_384.image.size == 384
        assert bool(cfg_384.image.apply_clahe) is True
        assert compute_cache_tag(cfg_384) == "v2_s384_crop1_clahe1_clip2.0_grid8x8"

        cfg_noclahe = build_cache_config(parse_args(["--no-clahe"]))
        assert cfg_noclahe.image.size == 256
        assert bool(cfg_noclahe.image.apply_clahe) is False
        assert compute_cache_tag(cfg_noclahe) == "v2_s256_crop1_clahe0"

        cfg_both = build_cache_config(parse_args(["--size", "384", "--no-clahe"]))
        assert compute_cache_tag(cfg_both) == "v2_s384_crop1_clahe0"

    def test_isolated_manifests_and_drive_dirs_without_touching_existing(self, tmp_path):
        from scripts.build_cache import build_cache_config, get_drive_cache_dir, parse_args

        # Existing 256 cache
        cfg_256 = build_cache_config(parse_args([]))
        cfg_256.output.cache_root = str(tmp_path / "cache")
        cfg_256.output.drive_root = str(tmp_path / "drive")
        cfg_256.output.cache_drive = str(tmp_path / "drive" / "cache")
        write_manifest({"aptos": 10}, cfg=cfg_256, merge=False)
        marker_256 = cache_dir(cfg_256) / "aptos" / "existing.png"
        marker_256.parent.mkdir(parents=True, exist_ok=True)
        marker_256.write_bytes(b"original_256")

        # Build config for 384 and noclahe caches
        for extra_args, expected_size, expected_clahe in [
            (["--size", "384"], 384, True),
            (["--no-clahe"], 256, False),
        ]:
            cfg_new = build_cache_config(parse_args(extra_args))
            cfg_new.output.cache_root = str(tmp_path / "cache")
            cfg_new.output.drive_root = str(tmp_path / "drive")
            cfg_new.output.cache_drive = str(tmp_path / "drive" / "cache")

            assert cache_dir(cfg_new) != cache_dir(cfg_256)
            assert get_drive_cache_dir(cfg_new) != get_drive_cache_dir(cfg_256)

            write_manifest({"aptos": 10}, cfg=cfg_new, merge=False)
            manifest = validate_cache_manifest(cfg_new)
            assert manifest["settings"]["image_size"] == expected_size
            assert manifest["settings"]["apply_clahe"] is expected_clahe

        # Existing 256 cache must remain untouched
        assert marker_256.read_bytes() == b"original_256"
        assert validate_cache_manifest(cfg_256)["settings"]["image_size"] == 256

    def test_stage1_preprocess_384_and_no_clahe_outputs(self):
        img, _ = _make_fundus_circle(size=400, radius=150)

        out_384 = crop_and_enhance(img, target_size=384, apply_clahe=True)
        assert out_384.shape == (384, 384, 3)
        assert out_384.dtype == np.uint8
        assert np.all(out_384[0, 0] == 0)

        out_256_noclahe = crop_and_enhance(img, target_size=256, apply_clahe=False)
        assert out_256_noclahe.shape == (256, 256, 3)
        assert out_256_noclahe.dtype == np.uint8
        assert np.all(out_256_noclahe[0, 0] == 0)


class TestCacheTagSelectionAndAugmentations:
    def test_select_cache_tag_via_set(self, tmp_path):
        cfg = load_config()
        cfg.output.cache_root = str(tmp_path)
        apply_overrides(cfg, ["output.cache_tag=v2_s384_crop1_clahe1_clip2.0_grid8x8"])
        sync_image_cfg_from_cache_tag(cfg)

        assert compute_cache_tag(cfg) == "v2_s384_crop1_clahe1_clip2.0_grid8x8"
        assert cfg.image.size == 384
        assert cfg.image.apply_clahe is True

        write_manifest({"eyepacs_train": 2}, cfg=cfg, merge=False)
        manifest = validate_cache_manifest(cfg)
        assert manifest["cache_tag"] == "v2_s384_crop1_clahe1_clip2.0_grid8x8"

        # Also test noclahe tag selection
        cfg2 = load_config()
        cfg2.output.cache_root = str(tmp_path)
        apply_overrides(cfg2, ["output.cache_tag=v2_s256_crop1_clahe0"])
        sync_image_cfg_from_cache_tag(cfg2)
        assert compute_cache_tag(cfg2) == "v2_s256_crop1_clahe0"
        assert cfg2.image.size == 256
        assert cfg2.image.apply_clahe is False
        write_manifest({"eyepacs_train": 2}, cfg=cfg2, merge=False)
        assert validate_cache_manifest(cfg2)["settings"]["apply_clahe"] is False

    def test_masks_stay_zero_for_robust_and_colour_augmentations(self):
        img, mask = _make_fundus_circle(size=256, radius=90)
        bg_mask = ~mask

        rng = np.random.default_rng(123)
        # Force all three corruptions (noise, blur, JPEG) on
        out_robust = apply_robust_augment(
            img,
            p_noise=1.0,
            noise_std_range=(10.0, 16.0),
            p_blur=1.0,
            blur_sigma_range=(1.0, 2.0),
            p_jpeg=1.0,
            jpeg_quality_range=(30, 50),
            rng=rng,
        )
        assert out_robust.shape == img.shape
        assert out_robust.dtype == np.uint8
        assert np.all(out_robust[bg_mask] == 0), "Background mask pixels became non-zero under robust aug!"
        assert not np.array_equal(out_robust[mask], img[mask]), "Foreground pixels were not augmented!"

        # RandomRobustAugment PIL wrapper preserves zero background
        pil_out = RandomRobustAugment(p_noise=1.0, p_blur=1.0, p_jpeg=1.0)(
            Image.fromarray(img), rng=np.random.default_rng(42)
        )
        arr_pil_out = np.array(pil_out)
        assert arr_pil_out.shape == (256, 256, 3)
        assert np.all(arr_pil_out[bg_mask] == 0)

        # RandomColourCast & MaskPreservingColorJitter preserve zero background
        cast_out = apply_colour_cast(img, rng=np.random.default_rng(99))
        assert cast_out.shape == (256, 256, 3)
        assert np.all(cast_out[bg_mask] == 0)
        assert not np.array_equal(cast_out[mask], img[mask])

        jit_out = np.array(MaskPreservingColorJitter(0.25, 0.25, 0.25, 0.05)(Image.fromarray(img)))
        assert jit_out.shape == (256, 256, 3)
        assert np.all(jit_out[bg_mask] == 0)

        rcast_out = np.array(RandomColourCast(p=1.0)(Image.fromarray(img), rng=np.random.default_rng(7)))
        assert rcast_out.shape == (256, 256, 3)
        assert np.all(rcast_out[bg_mask] == 0)

    @pytest.mark.parametrize("img_size", [256, 384])
    def test_dataset_augmentation_shapes_and_train_only_behavior(self, tmp_path, img_size):
        cfg = load_config()
        cfg.output.cache_root = str(tmp_path)
        apply_overrides(cfg, [
            f"image.size={img_size}",
            "train.aug.colour=on",
            "train.aug.robust=on",
        ])

        colour_on, robust_on = get_aug_flags(cfg)
        assert colour_on is True
        assert robust_on is True

        write_manifest({"eyepacs_train": 1}, cfg=cfg, merge=False)
        img, _ = _make_fundus_circle(size=img_size, radius=img_size // 3)
        cp = cache_path("eyepacs_train", "10_left.jpg", cfg)
        cp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(cp)

        df = pd.DataFrame([{"image_id": "10_left.jpg", "grade": 2, "source": "eyepacs_train"}])

        # Train dataset: applies colour + robust, preserves shape and corner background zero value
        ds_train = CachedFundusDataset(df, cfg=cfg, train=True, task="referable")
        assert ds_train.colour_aug_enabled is True
        assert ds_train.robust_aug_enabled is True
        t_train, lbl_train = ds_train[0]
        assert t_train.shape == (3, img_size, img_size)
        assert t_train.dtype == torch.float32
        assert lbl_train.item() == 1.0

        # Corners stay strictly background (0 prior to normalization -> -mean/std after)
        expected_bg = torch.tensor([-m / s for m, s in zip(cfg.image.mean, cfg.image.std)], dtype=torch.float32)
        for r, c in [(0, 0), (0, img_size - 1), (img_size - 1, 0), (img_size - 1, img_size - 1)]:
            assert torch.allclose(t_train[:, r, c], expected_bg, atol=1e-5)

        # Val dataset: NEVER applies train augmentations (perfectly deterministic)
        ds_val = CachedFundusDataset(df, cfg=cfg, train=False, task="referable")
        assert ds_val.colour_aug_enabled is False
        assert ds_val.robust_aug_enabled is False
        t_val1, _ = ds_val[0]
        t_val2, _ = ds_val[0]
        assert t_val1.shape == (3, img_size, img_size)
        assert torch.equal(t_val1, t_val2)


class TestTwoSourceMixingAndRunNaming:
    def test_source_mixing_and_eyepacs_val_only_selection(self, tmp_path):
        from scripts.train import (
            load_training_dataframe,
            normalize_training_sources,
            verify_training_leakage,
        )

        # Reject val/test sources
        with pytest.raises(ValueError, match="Unsupported training source"):
            normalize_training_sources(["eyepacs_val"])
        with pytest.raises(ValueError, match="Unsupported training source"):
            normalize_training_sources(["aptos_test"])

        norm = normalize_training_sources(["eyepacs_train", "aptos"])
        assert norm == ["eyepacs_train", "aptos_train"]

        cfg = load_config()
        cfg.output.cache_root = str(tmp_path / "cache")
        cfg.output.splits = str(tmp_path / "splits")
        (tmp_path / "splits").mkdir(parents=True)

        # Create synthetic splits
        df_ep_train = pd.DataFrame([
            {"source": "eyepacs_train", "image_id": "1_left.jpg", "grade": 0, "referable": 0, "patient_id": "1", "eye": "left"},
            {"source": "eyepacs_train", "image_id": "2_left.jpg", "grade": 2, "referable": 1, "patient_id": "2", "eye": "left"},
        ])
        df_ep_val = pd.DataFrame([
            {"source": "eyepacs_val", "image_id": "3_left.jpg", "grade": 0, "referable": 0, "patient_id": "3", "eye": "left"},
        ])
        df_apt_train = pd.DataFrame([
            {"source": "aptos", "image_id": "a001.png", "grade": 3, "referable": 1, "patient_id": None, "eye": None},
            {"source": "aptos", "image_id": "a002.png", "grade": 1, "referable": 0, "patient_id": None, "eye": None},
        ])
        df_apt_test = pd.DataFrame([
            {"source": "aptos", "image_id": "a999.png", "grade": 2, "referable": 1, "patient_id": None, "eye": None},
        ])

        df_ep_train.to_csv(tmp_path / "splits" / "eyepacs_train.csv", index=False)
        df_ep_val.to_csv(tmp_path / "splits" / "eyepacs_val.csv", index=False)
        df_apt_train.to_csv(tmp_path / "splits" / "aptos_train.csv", index=False)
        df_apt_test.to_csv(tmp_path / "splits" / "aptos_test.csv", index=False)

        df_mixed, counts = load_training_dataframe(["eyepacs_train", "aptos_train"], cfg)
        assert counts == {"eyepacs_train": 2, "aptos_train": 2}
        assert len(df_mixed) == 4
        assert set(df_mixed["source"]) == {"eyepacs_train", "aptos"}

        # Must pass leakage guard cleanly (despite NaN patient_ids in aptos)
        verify_training_leakage(df_mixed, df_ep_val, cfg)

        # Must populate cache for both sources and load cleanly through CachedFundusDataset
        write_manifest({"eyepacs_train": 2, "aptos": 2}, cfg=cfg, merge=False)
        img, _ = _make_fundus_circle(size=256, radius=90)
        for src_dir, iid in [
            ("eyepacs_train", "1_left.jpg"),
            ("eyepacs_train", "2_left.jpg"),
            ("aptos", "a001.png"),
            ("aptos", "a002.png"),
        ]:
            cp = cache_path(src_dir, iid, cfg)
            cp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(cp)

        ds_mixed = CachedFundusDataset(df_mixed, cfg=cfg, train=True, task="referable")
        assert len(ds_mixed) == 4

        # Leakage check catches EyePACS patient overlap
        df_leaky_ep = pd.concat([
            df_mixed,
            pd.DataFrame([{"source": "eyepacs_train", "image_id": "3_right.jpg", "grade": 1, "referable": 0, "patient_id": "3", "eye": "right"}]),
        ], ignore_index=True)
        with pytest.raises(AssertionError, match="leakage"):
            verify_training_leakage(df_leaky_ep, df_ep_val, cfg)

    def test_ablation_run_naming(self):
        from scripts.train import resolve_run_name

        # Baseline
        cfg0 = load_config()
        assert resolve_run_name("efficientnet_b0", "referable", 42, cfg0, ["eyepacs_train"]) == (
            "efficientnet_b0_referable_seed42"
        )

        # 384 cache
        cfg384 = load_config()
        apply_overrides(cfg384, ["image.size=384"])
        name_384 = resolve_run_name("efficientnet_b0", "referable", 42, cfg384, ["eyepacs_train"])
        assert "s384" in name_384

        # No CLAHE
        cfg_noclahe = load_config()
        apply_overrides(cfg_noclahe, ["image.apply_clahe=false"])
        name_nc = resolve_run_name("efficientnet_b0", "referable", 42, cfg_noclahe, ["eyepacs_train"])
        assert "noclahe" in name_nc

        # Colour + robust augmentations + two sources
        cfg_aug = load_config()
        apply_overrides(cfg_aug, ["train.aug.colour=on", "train.aug.robust=on"])
        name_aug = resolve_run_name(
            "efficientnet_b0", "referable", 42, cfg_aug, ["eyepacs_train", "aptos_train"]
        )
        assert "eyepacs_aptos" in name_aug
        assert "augcolour" in name_aug
        assert "augrobust" in name_aug


class TestAggregateAblations:
    def test_aggregate_ablations_builds_single_table(self, tmp_path):
        from scripts.aggregate_ablations import main as agg_ablations_main

        reports_root = tmp_path / "reports"
        out_dir = reports_root / "ablations"

        def _make_results(val_auc, val_sens, thresh, ep_auc, apt_auc):
            return {
                "operating_threshold": thresh,
                "calibration": {
                    "operating_threshold": thresh,
                    "validation_metrics": {"auc": val_auc, "sensitivity": val_sens},
                },
                "datasets": {
                    "eyepacs_val": {
                        "auc": {"val": val_auc},
                        "sensitivity": {"val": val_sens},
                        "specificity": {"val": 0.9000},
                    },
                    "eyepacs_test": {
                        "auc": {"val": ep_auc},
                        "sensitivity": {"val": 0.8500},
                        "specificity": {"val": 0.8950},
                    },
                    "aptos_deduped": {
                        "auc": {"val": apt_auc},
                        "sensitivity": {"val": 0.8200},
                        "specificity": {"val": 0.9100},
                    },
                    "messidor2_test": {
                        "auc": {"val": 0.9100},
                        "sensitivity": {"val": 0.8000},
                        "specificity": {"val": 0.9200},
                    },
                    "idrid_test": {
                        "auc": {"val": 0.9300},
                        "sensitivity": {"val": 0.8400},
                        "specificity": {"val": 0.8900},
                    },
                },
            }

        for rname, payload in [
            ("b0_baseline_s42", _make_results(0.9400, 0.8600, 0.2800, 0.9420, 0.9550)),
            ("b0_s384_s42", _make_results(0.9510, 0.8800, 0.2650, 0.9500, 0.9620)),
        ]:
            rdir = reports_root / rname
            rdir.mkdir(parents=True)
            with open(rdir / "results.json", "w", encoding="utf-8") as f:
                json.dump(payload, f)

        agg_ablations_main([
            "--runs", "b0_baseline_s42", "b0_s384_s42",
            "--reports-root", str(reports_root),
            "--output-dir", str(out_dir),
            "--baseline", "b0_baseline_s42",
        ])

        md_path = out_dir / "ablations_table.md"
        json_path = out_dir / "ablations_results.json"
        csv_path = out_dir / "ablations_table.csv"
        assert md_path.exists()
        assert json_path.exists()
        assert csv_path.exists()

        md = md_path.read_text(encoding="utf-8")
        assert "eyepacs_val AUC" in md
        assert "eyepacs_val Sens@90Spec" in md
        assert "eyepacs_test AUC" in md
        assert "aptos_deduped Sens" in md
        assert "messidor2_test Spec" in md
        assert "idrid_test AUC" in md
        assert "b0_baseline_s42" in md
        assert "b0_s384_s42" in md
        assert "0.9510" in md

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data["rows"]) == 2
        assert data["rows"][1]["deltas_vs_baseline"]["val_auc_delta"] == pytest.approx(0.0110)

        df_csv = pd.read_csv(csv_path)
        assert len(df_csv) == 2
        assert math.isclose(df_csv.loc[1, "eyepacs_val_auc"], 0.9510, abs_tol=1e-6)
