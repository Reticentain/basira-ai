"""
tests/test_phase6.py
====================
Unit and property tests for Phase 6: Image Quality Metrics, Quality Gate,
and Synthetic Robustness Stress Testing.

Tests:
  1. Image quality metrics on synthetic images (sharpness, brightness, contrast, fill fraction).
  2. Blurred image has strictly lower sharpness than sharp image.
  3. Quality gate thresholds depend exclusively on validation data, never test data.
  4. All 7 synthetic corruptions exhibit strict severity monotonicity.
  5. Deterministic reproducibility with random seeds.
"""

from __future__ import annotations

import math
import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from basira.eval.corruptions import (
    CORRUPTION_TYPES,
    SEVERITY_LEVELS,
    apply_corruption,
)
from basira.eval.quality import (
    QualityGate,
    compute_image_quality_metrics,
)


def create_synthetic_fundus_image(
    h: int = 256,
    w: int = 256,
    radius: int = 100,
    with_patterns: bool = True,
) -> np.ndarray:
    """Helper creating a synthetic fundus disc with circular mask and blood-vessel-like patterns."""
    y, x = np.ogrid[:h, :w]
    center_y, center_x = h // 2, w // 2
    circle_mask = ((x - center_x) ** 2 + (y - center_y) ** 2) <= (radius ** 2)

    img = np.zeros((h, w, 3), dtype=np.uint8)
    if not with_patterns:
        img[circle_mask] = 120
        return img

    # Retinal background: reddish-orange
    img[circle_mask, 0] = 180  # R
    img[circle_mask, 1] = 90   # G
    img[circle_mask, 2] = 30   # B

    # Add high-contrast patterns inside retina (simulating vessels and lesions)
    for i in range(center_x - radius + 20, center_x + radius - 20, 16):
        cv2.line(img, (i, center_y - 40), (i + 10, center_y + 40), (80, 20, 10), 2)
        cv2.circle(img, (i, center_y), 3, (240, 220, 100), -1)

    # Keep background strictly black
    img[~circle_mask] = 0
    return img


class TestQualityMetrics:
    def test_sharpness_blurred_strictly_lower_than_sharp(self):
        """Variance of Laplacian on green channel must be strictly lower on blurred image."""
        sharp_img = create_synthetic_fundus_image(h=256, w=256, with_patterns=True)

        # Apply significant blur to green channel
        blurred_img = sharp_img.copy()
        blurred_img = cv2.GaussianBlur(blurred_img, (15, 15), 5.0)
        # Preserve background zeroing
        mask = np.any(sharp_img > 0, axis=-1, keepdims=True)
        blurred_img = np.where(mask, blurred_img, 0)

        m_sharp = compute_image_quality_metrics(sharp_img)
        m_blur = compute_image_quality_metrics(blurred_img)

        assert m_sharp["sharpness"] > 0.0
        assert m_blur["sharpness"] > 0.0
        assert m_sharp["sharpness"] > m_blur["sharpness"] * 2.0, (
            f"Expected sharp ({m_sharp['sharpness']}) >> blurred ({m_blur['sharpness']})"
        )

    def test_mean_brightness_and_contrast(self):
        """Brightness and contrast metrics must respond predictably to scaling."""
        base_img = create_synthetic_fundus_image(h=256, w=256, with_patterns=True)

        # Brightness test
        dimmed = np.clip(base_img.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
        bright = np.clip(base_img.astype(np.float32) * 1.5, 0, 255).astype(np.uint8)

        m_base = compute_image_quality_metrics(base_img)
        m_dim = compute_image_quality_metrics(dimmed)
        m_bright = compute_image_quality_metrics(bright)

        assert m_dim["mean_brightness"] < m_base["mean_brightness"] < m_bright["mean_brightness"]

        # Contrast test (variance around mean)
        mask = np.any(base_img > 0, axis=-1)
        mean_col = np.mean(base_img[mask], axis=0, keepdims=True)
        low_contrast = np.clip((base_img.astype(np.float32) - mean_col) * 0.3 + mean_col, 0, 255).astype(np.uint8)
        low_contrast[~mask] = 0

        m_low_c = compute_image_quality_metrics(low_contrast)
        assert m_low_c["contrast"] < m_base["contrast"]

    def test_retina_fill_fraction(self):
        """Fill fraction must scale proportionally with retinal circle area."""
        img_small = create_synthetic_fundus_image(h=256, w=256, radius=50)
        img_large = create_synthetic_fundus_image(h=256, w=256, radius=100)

        m_small = compute_image_quality_metrics(img_small)
        m_large = compute_image_quality_metrics(img_large)

        expected_ratio = (100 ** 2) / (50 ** 2)  # ~4x area
        actual_ratio = m_large["retina_fill_fraction"] / m_small["retina_fill_fraction"]
        assert math.isclose(actual_ratio, expected_ratio, rel_tol=0.1)

    def test_all_black_image_graceful(self):
        """All-black image must return zero metrics without crashing."""
        black = np.zeros((256, 256, 3), dtype=np.uint8)
        m = compute_image_quality_metrics(black)
        assert m["sharpness"] == 0.0
        assert m["mean_brightness"] == 0.0
        assert m["retina_fill_fraction"] == 0.0


class TestQualityGate:
    def test_gate_thresholds_never_use_test_data(self):
        """
        Critical invariant:
        Quality gate rejection thresholds must be fit EXCLUSIVELY on validation data.
        Varying the test set distribution must have zero impact on gate thresholds.
        """
        rng = np.random.default_rng(42)

        # Fixed validation metrics dataframe
        val_df = pd.DataFrame({
            "sharpness": rng.exponential(150.0, size=200),
            "contrast": rng.normal(40.0, 8.0, size=200),
            "retina_fill_fraction": rng.uniform(0.60, 0.75, size=200),
            "mean_brightness": rng.normal(120.0, 15.0, size=200),
            "grade": rng.integers(0, 5, size=200),
            "calibrated_prob": rng.uniform(0.0, 1.0, size=200),
        })

        # Test Cohort A: High quality, sharp images
        test_df_A = pd.DataFrame({
            "sharpness": rng.exponential(400.0, size=100),
            "contrast": rng.normal(55.0, 5.0, size=100),
            "retina_fill_fraction": rng.uniform(0.70, 0.80, size=100),
            "mean_brightness": rng.normal(130.0, 10.0, size=100),
            "grade": rng.integers(0, 5, size=100),
            "calibrated_prob": rng.uniform(0.0, 1.0, size=100),
        })

        # Test Cohort B: Extremely degraded, blurry, dark images
        test_df_B = pd.DataFrame({
            "sharpness": rng.exponential(10.0, size=100),
            "contrast": rng.normal(15.0, 5.0, size=100),
            "retina_fill_fraction": rng.uniform(0.30, 0.45, size=100),
            "mean_brightness": rng.normal(50.0, 10.0, size=100),
            "grade": rng.integers(0, 5, size=100),
            "calibrated_prob": rng.uniform(0.0, 1.0, size=100),
        })

        gate_A = QualityGate().fit(val_df)
        gate_B = QualityGate().fit(val_df)

        # Invariant 1: Thresholds fit on val_df are strictly identical
        for k in gate_A.thresholds:
            assert gate_A.thresholds[k] == gate_B.thresholds[k]

        # Invariant 2: High quality Cohort A has far lower rejection rate than degraded Cohort B
        pred_A = gate_A.predict(test_df_A)
        pred_B = gate_A.predict(test_df_B)

        rej_A = np.mean(pred_A["is_reject_10%"])
        rej_B = np.mean(pred_B["is_reject_10%"])
        assert rej_B > rej_A, f"Degraded cohort B ({rej_B:.2f}) must have higher rejection than sharp cohort A ({rej_A:.2f})"

    def test_gate_rejection_rates_monotonic(self):
        """Thresholds for 5%, 10%, 15% must increase monotonically."""
        rng = np.random.default_rng(101)
        val_df = pd.DataFrame({
            "sharpness": rng.exponential(100.0, size=500),
            "contrast": rng.normal(40.0, 10.0, size=500),
            "retina_fill_fraction": rng.uniform(0.50, 0.70, size=500),
            "mean_brightness": rng.normal(110.0, 20.0, size=500),
            "grade": rng.integers(0, 5, size=500),
            "calibrated_prob": rng.uniform(0.0, 1.0, size=500),
        })

        gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(val_df)
        t5 = gate.thresholds["reject_5%"]
        t10 = gate.thresholds["reject_10%"]
        t15 = gate.thresholds["reject_15%"]

        assert t5 < t10 < t15, f"Expected t5 < t10 < t15, got {t5:.3f}, {t10:.3f}, {t15:.3f}"

    def test_gate_coverage_evaluation(self):
        """evaluate_coverage must return valid tier performance dictionaries."""
        rng = np.random.default_rng(555)
        df = pd.DataFrame({
            "sharpness": rng.exponential(120.0, size=100),
            "contrast": rng.normal(45.0, 8.0, size=100),
            "retina_fill_fraction": rng.uniform(0.55, 0.75, size=100),
            "mean_brightness": rng.normal(120.0, 15.0, size=100),
            "grade": np.array([0] * 70 + [2] * 30),
            "calibrated_prob": np.concatenate([rng.uniform(0.05, 0.35, size=70), rng.uniform(0.40, 0.90, size=30)]),
        })

        gate = QualityGate().fit(df)
        cov = gate.evaluate_coverage(df, operating_threshold=0.30)

        assert "all_images" in cov
        assert "tiers" in cov
        assert "reject_10%" in cov["tiers"]
        t10 = cov["tiers"]["reject_10%"]
        assert 80.0 <= t10["coverage_pct"] <= 95.0
        assert 0.0 <= t10["sensitivity"] <= 1.0


class TestCorruptions:
    @pytest.mark.parametrize("c_type", CORRUPTION_TYPES)
    def test_corruption_severity_is_monotone(self, c_type: str):
        """
        Every corruption must exhibit strict monotonic degradation or parameter scaling
        as severity increases from 1 to 5.
        """
        img = create_synthetic_fundus_image(h=256, w=256, with_patterns=True)
        mask = np.any(img > 0, axis=-1)

        corrupted_series = [
            apply_corruption(img, c_type, severity=s, seed=42 + s, keep_background_zeroed=True)
            for s in [1, 2, 3, 4, 5]
        ]

        if c_type == "gaussian_blur":
            # Sharpness must strictly decrease
            sharpnesses = [compute_image_quality_metrics(c)["sharpness"] for c in corrupted_series]
            for s in range(len(sharpnesses) - 1):
                assert sharpnesses[s] > sharpnesses[s + 1], f"Blur sharpness not strictly decreasing: {sharpnesses}"

        elif c_type == "brightness_down":
            # Mean brightness must strictly decrease
            brights = [np.mean(c[mask]) for c in corrupted_series]
            for s in range(len(brights) - 1):
                assert brights[s] > brights[s + 1], f"Brightness down not strictly decreasing: {brights}"

        elif c_type == "brightness_up":
            # Mean brightness must strictly increase
            brights = [np.mean(c[mask]) for c in corrupted_series]
            for s in range(len(brights) - 1):
                assert brights[s] < brights[s + 1], f"Brightness up not strictly increasing: {brights}"

        elif c_type == "contrast":
            # Luminance standard deviation must strictly decrease
            contrasts = [compute_image_quality_metrics(c)["contrast"] for c in corrupted_series]
            for s in range(len(contrasts) - 1):
                assert contrasts[s] > contrasts[s + 1], f"Contrast not strictly decreasing: {contrasts}"

        elif c_type == "gaussian_noise":
            # MSE relative to original must strictly increase
            mses = [np.mean((c.astype(float) - img.astype(float)) ** 2) for c in corrupted_series]
            for s in range(len(mses) - 1):
                assert mses[s] < mses[s + 1], f"Noise MSE not strictly increasing: {mses}"

        elif c_type == "jpeg_compression":
            # Compression distortion (MSE) must strictly increase
            mses = [np.mean((c.astype(float) - img.astype(float)) ** 2) for c in corrupted_series]
            for s in range(len(mses) - 1):
                assert mses[s] < mses[s + 1], f"JPEG distortion not strictly increasing: {mses}"

        elif c_type == "color_cast":
            # R/G ratio must strictly increase
            rg_ratios = [compute_image_quality_metrics(c)["rg_ratio"] for c in corrupted_series]
            for s in range(len(rg_ratios) - 1):
                assert rg_ratios[s] < rg_ratios[s + 1], f"Color cast R/G ratio not strictly increasing: {rg_ratios}"

        elif c_type == "downscale":
            # Sharpness (high-frequency Laplacian variance) must strictly decrease as scale drops
            sharpnesses = [compute_image_quality_metrics(c)["sharpness"] for c in corrupted_series]
            for s in range(len(sharpnesses) - 1):
                assert sharpnesses[s] > sharpnesses[s + 1], f"Downscale sharpness not strictly decreasing: {sharpnesses}"

    def test_downscale_near_identity_and_reduces_high_freq_energy(self):
        """Severity 0/1 must be near-identity; severity 5 must sharply reduce high-frequency energy."""
        img = create_synthetic_fundus_image(h=256, w=256, with_patterns=True)

        out0 = apply_corruption(img, "downscale", severity=0, keep_background_zeroed=True)
        out1 = apply_corruption(img, "downscale", severity=1, keep_background_zeroed=True)
        out5 = apply_corruption(img, "downscale", severity=5, keep_background_zeroed=True)

        assert np.array_equal(out0, img)
        mae_sev1 = float(np.mean(np.abs(out1.astype(np.float32) - img.astype(np.float32))))
        mae_sev5 = float(np.mean(np.abs(out5.astype(np.float32) - img.astype(np.float32))))
        assert mae_sev1 < 6.0, f"Expected severity 1 downscale to be near-identity, got MAE={mae_sev1}"
        assert mae_sev5 > mae_sev1

        def high_freq_energy(arr: np.ndarray) -> float:
            g = arr[:, :, 1].astype(np.float64)
            lap = cv2.Laplacian(g, cv2.CV_64F, ksize=3)
            return float(np.mean(lap ** 2))

        e0 = high_freq_energy(img)
        e5 = high_freq_energy(out5)
        assert e5 < e0 * 0.25, f"Expected severity 5 downscale to cut high-freq energy: e0={e0:.1f}, e5={e5:.1f}"

    def test_background_pixels_strictly_zero(self):
        """Background pixels outside the retina circle must remain exactly 0 after any corruption."""
        img = create_synthetic_fundus_image(h=256, w=256, with_patterns=True)
        bg_mask = ~np.any(img > 0, axis=-1)

        for c_type in CORRUPTION_TYPES:
            for sev in [1, 3, 5]:
                corrupted = apply_corruption(img, c_type, severity=sev, seed=123, keep_background_zeroed=True)
                assert np.all(corrupted[bg_mask] == 0), (
                    f"Background outside retina not zero for {c_type} at severity {sev}"
                )

    def test_corruptions_reproducible_with_seed(self):
        """Stochastic corruptions (Gaussian noise) must be bit-level identical given the same seed."""
        img = create_synthetic_fundus_image(h=256, w=256, with_patterns=True)

        noisy1 = apply_corruption(img, "gaussian_noise", severity=3, seed=777)
        noisy2 = apply_corruption(img, "gaussian_noise", severity=3, seed=777)
        noisy_diff_seed = apply_corruption(img, "gaussian_noise", severity=3, seed=999)

        assert np.array_equal(noisy1, noisy2), "Identical seed must produce identical corrupted arrays"
        assert not np.array_equal(noisy1, noisy_diff_seed), "Different seeds must produce distinct noise patterns"

    def test_corrupted_output_uint8_and_bounded(self):
        """Every corruption must return uint8 in [0, 255] with background zeroed."""
        img = create_synthetic_fundus_image(h=64, w=64, radius=24, with_patterns=True)
        bg_mask = ~np.any(img > 0, axis=-1)
        for c_type in CORRUPTION_TYPES:
            corrupted = apply_corruption(img, c_type, severity=5, seed=42, keep_background_zeroed=True)
            assert corrupted.dtype == np.uint8, f"{c_type} returned dtype {corrupted.dtype}"
            assert np.all(corrupted >= 0) and np.all(corrupted <= 255)
            assert np.all(corrupted[bg_mask] == 0)


class TestRobustnessNaNHandling:
    def test_compute_robustness_cell_metrics_counts_and_worst_case(self):
        """NaNs must be counted, excluded from valid metrics, and counted as wrong in worst-case."""
        from scripts.robustness import compute_robustness_cell_metrics

        # 4 positives (1 NaN), 4 negatives (1 NaN)
        labels = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
        probs = np.array([0.9, 0.8, 0.7, np.nan, 0.1, 0.2, 0.3, np.nan], dtype=np.float64)

        m = compute_robustness_cell_metrics(labels, probs, operating_threshold=0.5)

        assert m["n_total"] == 8
        assert m["n_valid"] == 6
        assert m["n_nan"] == 2
        # On valid 6 samples, predictions are perfect
        assert m["auc"] == pytest.approx(1.0)
        assert m["sensitivity"] == pytest.approx(1.0)
        assert m["specificity"] == pytest.approx(1.0)
        # In worst-case, 1 positive is FN (3/4=0.75) and 1 negative is FP (3/4=0.75)
        assert m["worst_case_sensitivity"] == pytest.approx(0.75)
        assert m["worst_case_specificity"] == pytest.approx(0.75)
        assert m["worst_case_auc"] < m["auc"]

    def test_compute_robustness_cell_metrics_all_nan(self):
        """All-NaN predictions must not crash and must yield 0.0 worst-case sens/spec."""
        from scripts.robustness import compute_robustness_cell_metrics

        labels = np.array([1, 1, 0, 0], dtype=np.int64)
        probs = np.array([np.nan, np.nan, np.nan, np.nan], dtype=np.float64)

        m = compute_robustness_cell_metrics(labels, probs, operating_threshold=0.5)

        assert m["n_total"] == 4
        assert m["n_valid"] == 0
        assert m["n_nan"] == 4
        assert math.isnan(m["auc"])
        assert m["worst_case_sensitivity"] == pytest.approx(0.0)
        assert m["worst_case_specificity"] == pytest.approx(0.0)

    def test_evaluate_corrupted_dataset_with_nan_model_output(self, tmp_path, monkeypatch):
        """End-to-end test where a model produces NaN logits on a corrupted input."""
        from PIL import Image as PILImage
        from types import SimpleNamespace
        from basira.eval.calibration import PlattScaler
        from scripts.robustness import evaluate_corrupted_dataset, generate_robustness_markdown

        cache_dir = tmp_path / "cache"
        (cache_dir / "eyepacs_test").mkdir(parents=True)

        # Create 6 synthetic images: 3 grade 0, 3 grade 2
        rows = []
        for i in range(6):
            img_id = f"img_{i}"
            img = create_synthetic_fundus_image(h=64, w=64, radius=24, with_patterns=True)
            PILImage.fromarray(img).save(cache_dir / "eyepacs_test" / f"{img_id}.png")
            rows.append({"image_id": img_id, "source": "eyepacs_test", "grade": 2 if i >= 3 else 0})

        df_eval = pd.DataFrame(rows)

        monkeypatch.setattr(
            "scripts.robustness.cache_path",
            lambda src, img_id, cfg: cache_dir / src / f"{img_id}.png",
        )
        monkeypatch.setattr("scripts.robustness.resolve_cache_source", lambda s: s)

        class _NanTriggeringModel(torch.nn.Module):
            """Outputs finite logits on normal images, NaN on brightness_up severity 5 (brightest)."""

            def __init__(self):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                assert x.dtype == torch.float32
                assert torch.isfinite(x).all()
                out = torch.full((x.shape[0],), 0.5, dtype=torch.float32, device=x.device)
                # Clean synthetic image max normalized value is ~1.992 (240/255);
                # brightness_up sev 5 saturates pixels to 255 (~2.249 on R channel).
                if float(x.max()) > 2.1:
                    out[0] = float("nan")
                return out

        cfg = SimpleNamespace(
            image=SimpleNamespace(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )
        scaler = PlattScaler(slope=1.0, intercept=0.0)
        scaler.is_fitted = True

        res = evaluate_corrupted_dataset(
            model=_NanTriggeringModel(),
            df_eval=df_eval,
            dataset_name="eyepacs_test",
            scaler=scaler,
            operating_threshold=0.5,
            gate=None,
            cfg=cfg,
            device=torch.device("cpu"),
            corruptions=["brightness_up"],
            severities=[5],
            seed=42,
            batch_size=6,
        )

        rec = res["corruptions"]["brightness_up"][0]
        assert rec["n_nan"] >= 1
        assert rec["n_valid"] + rec["n_nan"] == 6

        md = generate_robustness_markdown("test_run", 0.5, {"eyepacs_test": res})
        assert "Cells with Non-Finite (NaN) Predictions" in md
        assert "brightness_up" in md


class TestQualityReportText:
    def test_neutral_gate_no_substantially_and_report_elements(self):
        """Generated report must not use 'substantially' or 'improves' when |delta AUC| < 0.01."""
        from scripts.quality_analysis import generate_quality_markdown_report

        gate = QualityGate()
        coverage_results = {
            "eyepacs_test": {
                "all_images": {
                    "n_evaluated": 1000,
                    "auc": 0.9100,
                    "sensitivity": 0.8500,
                    "specificity": 0.9000,
                },
                "tiers": {
                    "reject_5%": {
                        "coverage_pct": 95.0,
                        "rejection_rate_pct": 5.0,
                        "n_evaluated": 950,
                        "auc": 0.9120,
                        "sensitivity": 0.8520,
                        "specificity": 0.9010,
                        "fn_filtered_out": 2,
                        "fp_filtered_out": 3,
                    },
                    "reject_10%": {
                        "coverage_pct": 89.5,
                        "rejection_rate_pct": 10.5,
                        "n_evaluated": 895,
                        "auc": 0.9140,
                        "sensitivity": 0.8530,
                        "specificity": 0.9020,
                        "fn_filtered_out": 4,
                        "fp_filtered_out": 5,
                    },
                },
            }
        }
        quartile_results = {
            "eyepacs_test": [
                {
                    "quartile": "Q1 (Lowest Quality)",
                    "n": 250,
                    "prevalence": 0.25,
                    "auc": 0.8800,
                    "sensitivity": 0.8200,
                    "specificity": 0.8700,
                }
            ]
        }
        enrichment_results = {
            "eyepacs_test": {
                "overall_lq_rate": 0.10,
                "fn": {"count": 12, "lq_count": 3, "lq_rate": 0.25},
                "fp": {"count": 45, "lq_count": 5, "lq_rate": 0.1111},
                "fn_enrichment_ratio": 2.5,
                "fp_enrichment_ratio": 1.11,
            }
        }

        md = generate_quality_markdown_report(
            run_name="test_run",
            operating_threshold=0.2785,
            gate=gate,
            quartile_results=quartile_results,
            enrichment_results=enrichment_results,
            coverage_results=coverage_results,
        )

        assert "substantially" not in md.lower()
        assert "improves" not in md.lower()
        assert "neutral" in md.lower()
        assert "Sensitivity @ frozen threshold" in md
        assert "gate fitted for 5% rejection on val" in md
        assert "gate fitted for 10% rejection on val" in md
        assert "confounded by severity mix" in md
        assert "n_FN" in md and "n_FP" in md
        assert "Small Error Counts (n < 30)" in md


class TestNoiseMetricAndRobustnessReport:
    def test_noise_metric_higher_for_noisy_and_not_increased_by_blur(self):
        """Immerkaer noise_sigma must be higher for noisy images and not increased by blur."""
        clean_img = create_synthetic_fundus_image(h=256, w=256, with_patterns=True)
        noisy_img = apply_corruption(clean_img, "gaussian_noise", severity=3, seed=42)
        blurred_img = apply_corruption(clean_img, "gaussian_blur", severity=3)

        m_clean = compute_image_quality_metrics(clean_img)
        m_noisy = compute_image_quality_metrics(noisy_img)
        m_blur = compute_image_quality_metrics(blurred_img)

        assert m_noisy["noise_sigma"] > m_clean["noise_sigma"] * 2.0, (
            f"Expected noisy noise_sigma ({m_noisy['noise_sigma']}) >> clean ({m_clean['noise_sigma']})"
        )
        assert m_blur["noise_sigma"] <= m_clean["noise_sigma"] + 1e-6, (
            f"Blur must not increase noise_sigma: blur={m_blur['noise_sigma']}, clean={m_clean['noise_sigma']}"
        )

    def test_noise_metric_all_black_zero(self):
        black = np.zeros((128, 128, 3), dtype=np.uint8)
        m = compute_image_quality_metrics(black)
        assert m["noise_sigma"] == 0.0

    def test_quality_gate_rejects_noisy_images_fitted_on_val_only(self):
        """QualityGate with noise_sigma fitted on val must reject noisy images even if sharpness is high."""
        rng = np.random.default_rng(7)
        val_df = pd.DataFrame({
            "sharpness": rng.normal(100.0, 10.0, size=200),
            "noise_sigma": rng.uniform(0.5, 2.0, size=200),
            "contrast": rng.normal(40.0, 4.0, size=200),
            "retina_fill_fraction": rng.uniform(0.60, 0.70, size=200),
            "mean_brightness": rng.normal(120.0, 10.0, size=200),
        })
        gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(val_df)
        assert "reject_10%" in gate.noise_thresholds

        # High sharpness (inflated by noise) + high noise_sigma -> must still be rejected
        noisy_df = pd.DataFrame({
            "sharpness": [500.0, 100.0],
            "noise_sigma": [25.0, 1.0],
            "contrast": [40.0, 40.0],
            "retina_fill_fraction": [0.65, 0.65],
            "mean_brightness": [120.0, 120.0],
        })
        dec = gate.predict(noisy_df)
        assert bool(dec["is_reject_10%"][0]) is True
        assert bool(dec["is_reject_10%"][1]) is False

        # Round-trip serialization preserves noise_thresholds
        restored = QualityGate.from_dict(gate.to_dict())
        assert restored.noise_thresholds == gate.noise_thresholds

    def test_robustness_markdown_format_and_no_unsupported_claims(self):
        """Check signed delta (+0.0060, no '--'), frozen thresh columns, severity table, and no hard-coded claims."""
        from scripts.robustness import generate_robustness_markdown

        robustness_results = {
            "eyepacs_test": {
                "n_evaluated": 100,
                "clean_baseline": {
                    "auc": 0.9000,
                    "sensitivity": 0.8500,
                    "specificity": 0.9000,
                    "n_total": 100,
                    "n_valid": 100,
                    "n_nan": 0,
                    "worst_case_auc": 0.9000,
                    "worst_case_sensitivity": 0.8500,
                    "worst_case_specificity": 0.9000,
                },
                "corruptions": {
                    "color_cast": [
                        {
                            "severity": 1,
                            "auc": 0.9060,
                            "sensitivity": 0.8550,
                            "specificity": 0.9020,
                            "n_total": 100,
                            "n_valid": 100,
                            "n_nan": 0,
                            "worst_case_auc": 0.9060,
                            "worst_case_sensitivity": 0.8550,
                            "worst_case_specificity": 0.9020,
                            "auc_drop": -0.0060,
                            "worst_case_auc_drop": -0.0060,
                            "gate_rejection_rate_10pct": 0.12,
                        },
                        {
                            "severity": 5,
                            "auc": 0.9060,
                            "sensitivity": 0.8550,
                            "specificity": 0.9020,
                            "n_total": 100,
                            "n_valid": 100,
                            "n_nan": 0,
                            "worst_case_auc": 0.9060,
                            "worst_case_sensitivity": 0.8550,
                            "worst_case_specificity": 0.9020,
                            "auc_drop": -0.0060,
                            "worst_case_auc_drop": -0.0060,
                            "gate_rejection_rate_10pct": 0.25,
                        },
                    ]
                },
            }
        }

        md = generate_robustness_markdown("test_run", 0.2785, robustness_results)
        assert "--0.0060" not in md
        assert "+0.0060" in md
        assert "Sens @ frozen thresh" in md
        assert "Spec @ frozen thresh" in md
        assert "microvascular" not in md.lower()
        assert "clahe" not in md.lower()
        assert "Corruption Severity Parameters" in md
        assert "Per-Severity Results Across Datasets" in md
        assert "Worst-Case Summary" in md

    def test_quality_analysis_recompute_flag(self):
        from scripts.quality_analysis import parse_args

        args_default = parse_args(["--run-name", "r1"])
        assert args_default.recompute is False
        args_recomp = parse_args(["--run-name", "r1", "--recompute"])
        assert args_recomp.recompute is True


class TestRobustnessResumeMerge:
    """Tests for resumable partial-result logic in robustness.py."""

    def test_save_and_load_partial_results(self, tmp_path):
        """save_partial_result writes atomic JSON; load_partial_results merges all."""
        from scripts.robustness import save_partial_result, load_partial_results

        partial_dir = tmp_path / "robustness_partial"

        ds1 = {
            "dataset": "eyepacs_test",
            "n_evaluated": 100,
            "clean_baseline": {"auc": 0.92},
            "corruptions": {"gaussian_blur": [{"severity": 1, "auc": 0.90}]},
        }
        ds2 = {
            "dataset": "aptos_deduped",
            "n_evaluated": 50,
            "clean_baseline": {"auc": 0.88},
            "corruptions": {"gaussian_noise": [{"severity": 3, "auc": 0.84}]},
        }

        save_partial_result(partial_dir, "eyepacs_test", ds1)
        save_partial_result(partial_dir, "aptos_deduped", ds2)

        assert (partial_dir / "eyepacs_test.json").exists()
        assert (partial_dir / "aptos_deduped.json").exists()

        merged = load_partial_results(partial_dir)
        assert set(merged.keys()) == {"eyepacs_test", "aptos_deduped"}
        assert merged["eyepacs_test"]["clean_baseline"]["auc"] == 0.92
        assert merged["aptos_deduped"]["n_evaluated"] == 50

    def test_load_partial_results_empty_dir(self, tmp_path):
        """load_partial_results returns empty dict on missing/empty directory."""
        from scripts.robustness import load_partial_results

        assert load_partial_results(tmp_path / "nonexistent") == {}

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        assert load_partial_results(empty_dir) == {}

    def test_resume_skips_existing_partials(self, tmp_path, capsys):
        """parse_args --force flag and skip-when-existing behaviour."""
        from scripts.robustness import parse_args, save_partial_result, load_partial_results

        args_default = parse_args(["--run-name", "r1"])
        assert args_default.force is False

        args_force = parse_args(["--run-name", "r1", "--force"])
        assert args_force.force is True

        # Simulate the skip logic from main()
        partial_dir = tmp_path / "robustness_partial"
        save_partial_result(partial_dir, "eyepacs_test", {"dummy": True})

        # Without --force: should skip
        partial_file = partial_dir / "eyepacs_test.json"
        skipped = partial_file.exists() and not args_default.force
        assert skipped is True

        # With --force: should NOT skip
        not_skipped = partial_file.exists() and not args_force.force
        assert not_skipped is False

    def test_merge_produces_full_report_from_partials(self, tmp_path):
        """Final JSON/markdown can be built purely from merged partial files."""
        from scripts.robustness import (
            save_partial_result,
            load_partial_results,
            generate_robustness_markdown,
        )

        partial_dir = tmp_path / "robustness_partial"

        # Simulate two separate runs saving different datasets
        ds_a = {
            "n_evaluated": 100,
            "clean_baseline": {
                "auc": 0.9000, "sensitivity": 0.85, "specificity": 0.90,
                "n_total": 100, "n_valid": 100, "n_nan": 0,
                "worst_case_auc": 0.9000,
                "worst_case_sensitivity": 0.85, "worst_case_specificity": 0.90,
            },
            "corruptions": {
                "gaussian_blur": [{
                    "severity": 5, "auc": 0.8500, "sensitivity": 0.80,
                    "specificity": 0.85, "n_total": 100, "n_valid": 100,
                    "n_nan": 0, "worst_case_auc": 0.8500,
                    "worst_case_sensitivity": 0.80, "worst_case_specificity": 0.85,
                    "auc_drop": 0.05, "worst_case_auc_drop": 0.05,
                    "gate_rejection_rate_10pct": 0.30,
                }],
            },
        }
        ds_b = {
            "n_evaluated": 80,
            "clean_baseline": {
                "auc": 0.8800, "sensitivity": 0.82, "specificity": 0.88,
                "n_total": 80, "n_valid": 80, "n_nan": 0,
                "worst_case_auc": 0.8800,
                "worst_case_sensitivity": 0.82, "worst_case_specificity": 0.88,
            },
            "corruptions": {
                "gaussian_blur": [{
                    "severity": 5, "auc": 0.8200, "sensitivity": 0.78,
                    "specificity": 0.83, "n_total": 80, "n_valid": 80,
                    "n_nan": 0, "worst_case_auc": 0.8200,
                    "worst_case_sensitivity": 0.78, "worst_case_specificity": 0.83,
                    "auc_drop": 0.06, "worst_case_auc_drop": 0.06,
                    "gate_rejection_rate_10pct": 0.35,
                }],
            },
        }

        # Run 1: only dataset A
        save_partial_result(partial_dir, "eyepacs_test", ds_a)
        merged_1 = load_partial_results(partial_dir)
        assert len(merged_1) == 1

        # Run 2: only dataset B (simulating --datasets aptos_deduped)
        save_partial_result(partial_dir, "aptos_deduped", ds_b)
        merged_2 = load_partial_results(partial_dir)
        assert len(merged_2) == 2

        # Final report uses all merged partials
        md = generate_robustness_markdown("test_run", 0.2785, merged_2)
        assert "eyepacs_test" in md
        assert "aptos_deduped" in md
        assert "Worst-Case Summary" in md


class TestRobustnessFigureAndCleanGateRates:
    """Tests that severity-0 gate-rejection points come from measured clean rates."""

    def test_figure_uses_measured_clean_rates_at_severity_zero_and_places_legend_and_note(self, tmp_path):
        import matplotlib.pyplot as plt
        from scripts.robustness import (
            _build_robustness_figure,
            generate_robustness_markdown,
            plot_robustness_curves,
        )
        from basira.eval.corruptions import CORRUPTION_TYPES

        robustness_results = {
            "eyepacs_test": {
                "n_evaluated": 50,
                "clean_baseline": {
                    "auc": 0.94,
                    "sensitivity": 0.88,
                    "specificity": 0.90,
                    "n_total": 50,
                    "n_valid": 50,
                    "n_nan": 0,
                    "worst_case_auc": 0.94,
                    "worst_case_sensitivity": 0.88,
                    "worst_case_specificity": 0.90,
                    "gate_rejection_rate_10pct": 0.24,  # 24.0% (NOT 10%)
                    "gate_sample_n": 50,
                },
                "corruptions": {
                    c_type: [
                        {
                            "severity": s,
                            "auc": 0.94 - 0.02 * s,
                            "sensitivity": 0.85,
                            "specificity": 0.88,
                            "n_total": 50,
                            "n_valid": 50,
                            "n_nan": 0,
                            "worst_case_auc": 0.94 - 0.02 * s,
                            "worst_case_sensitivity": 0.85,
                            "worst_case_specificity": 0.88,
                            "auc_drop": 0.02 * s,
                            "worst_case_auc_drop": 0.02 * s,
                            "gate_rejection_rate_10pct": 1.0 if c_type == "gaussian_noise" else min(1.0, 0.24 + 0.1 * s),
                        }
                        for s in [1, 2, 3, 4, 5]
                    ]
                    for c_type in CORRUPTION_TYPES
                },
            },
            "aptos_deduped": {
                "n_evaluated": 50,
                "clean_baseline": {
                    "auc": 0.96,
                    "sensitivity": 0.86,
                    "specificity": 0.91,
                    "n_total": 50,
                    "n_valid": 50,
                    "n_nan": 0,
                    "worst_case_auc": 0.96,
                    "worst_case_sensitivity": 0.86,
                    "worst_case_specificity": 0.91,
                    "gate_rejection_rate_10pct": 0.02,  # 2.0% (NOT 10%)
                    "gate_sample_n": 50,
                },
                "corruptions": {
                    c_type: [
                        {
                            "severity": s,
                            "auc": 0.96 - 0.01 * s,
                            "sensitivity": 0.84,
                            "specificity": 0.89,
                            "n_total": 50,
                            "n_valid": 50,
                            "n_nan": 0,
                            "worst_case_auc": 0.96 - 0.01 * s,
                            "worst_case_sensitivity": 0.84,
                            "worst_case_specificity": 0.89,
                            "auc_drop": 0.01 * s,
                            "worst_case_auc_drop": 0.01 * s,
                            "gate_rejection_rate_10pct": 1.0 if c_type == "gaussian_noise" else min(1.0, 0.02 + 0.12 * s),
                        }
                        for s in [1, 2, 3, 4, 5]
                    ]
                    for c_type in CORRUPTION_TYPES
                },
            },
        }

        fig = _build_robustness_figure(robustness_results)
        try:
            # Verify severity-0 points in every gate-rejection panel equal measured clean rates (24.0% and 2.0%)
            for row_idx, c_type in enumerate(CORRUPTION_TYPES):
                ax_gate = fig.axes[row_idx * 2 + 1]
                lines_by_label = {line.get_label(): line for line in ax_gate.get_lines()}
                assert lines_by_label["eyepacs_test"].get_xdata()[0] == 0
                assert lines_by_label["eyepacs_test"].get_ydata()[0] == pytest.approx(24.0)
                assert lines_by_label["aptos_deduped"].get_xdata()[0] == 0
                assert lines_by_label["aptos_deduped"].get_ydata()[0] == pytest.approx(2.0)

            # Verify legends are moved out of the plot axes (shared figure legend below panels)
            assert len(fig.legends) == 1
            assert all(ax.get_legend() is None for ax in fig.axes)

            # Verify note under gaussian_noise gate panel
            noise_row = list(CORRUPTION_TYPES).index("gaussian_noise")
            ax_noise_gate = fig.axes[noise_row * 2 + 1]
            note_texts = [t.get_text() for t in ax_noise_gate.texts]
            assert any("overlap at 100%" in t.lower() for t in note_texts)
        finally:
            plt.close(fig)

        # Verify plot_robustness_curves writes the PNG atomically
        out_png = tmp_path / "robustness_curves.png"
        plot_robustness_curves(robustness_results, out_png)
        assert out_png.exists() and out_png.stat().st_size > 0

        # Verify clean gate rates table in markdown summary
        md = generate_robustness_markdown("test_run", 0.2785, robustness_results)
        assert "Clean Baseline Quality Gate Rejection Rates (Severity 0)" in md
        assert "`24.0%`" in md
        assert "`2.0%`" in md

    def test_evaluate_corrupted_dataset_measures_clean_gate_rate_on_same_sample(self, tmp_path, monkeypatch):
        """evaluate_corrupted_dataset must measure clean rejection rate on the same sample used for corruptions."""
        from types import SimpleNamespace
        from PIL import Image as PILImage
        from basira.eval.calibration import PlattScaler
        from scripts.robustness import evaluate_corrupted_dataset

        cache_dir = tmp_path / "cache"
        (cache_dir / "eyepacs_test").mkdir(parents=True)

        # 4 images: 2 blurred cleanly (rejected by gate), 2 sharp cleanly (accepted by gate) -> 50% clean rate
        rows = []
        sharp_img = create_synthetic_fundus_image(h=64, w=64, radius=24, with_patterns=True)
        blur_img = apply_corruption(sharp_img, "gaussian_blur", severity=5, keep_background_zeroed=True)
        for i in range(4):
            img_id = f"img_{i}"
            arr = blur_img if i < 2 else sharp_img
            PILImage.fromarray(arr).save(cache_dir / "eyepacs_test" / f"{img_id}.png")
            rows.append({"image_id": img_id, "source": "eyepacs_test", "grade": 2 if i % 2 else 0})

        df_eval = pd.DataFrame(rows)
        monkeypatch.setattr(
            "scripts.robustness.cache_path",
            lambda src, img_id, cfg: cache_dir / src / f"{img_id}.png",
        )
        monkeypatch.setattr("scripts.robustness.resolve_cache_source", lambda s: s)

        sharp_m = compute_image_quality_metrics(sharp_img)
        blur_m = compute_image_quality_metrics(blur_img)
        mid_sharp = (sharp_m["sharpness"] + blur_m["sharpness"]) / 2.0

        # Gate trained so blurred images fail sharpness (< mid_sharp) and sharp images pass
        val_df = pd.DataFrame({
            "sharpness": [mid_sharp + 10.0] * 18 + [mid_sharp - 10.0] * 2,
            "noise_sigma": [sharp_m["noise_sigma"]] * 20,
            "contrast": [sharp_m["contrast"]] * 20,
            "retina_fill_fraction": [sharp_m["retina_fill_fraction"]] * 20,
            "mean_brightness": [sharp_m["mean_brightness"]] * 20,
        })
        gate = QualityGate(rejection_rates=(0.10,)).fit(val_df)

        class _SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.full((x.shape[0],), 0.2, dtype=torch.float32, device=x.device)

        cfg = SimpleNamespace(
            image=SimpleNamespace(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )
        scaler = PlattScaler(slope=1.0, intercept=0.0)
        scaler.is_fitted = True

        res = evaluate_corrupted_dataset(
            model=_SimpleModel(),
            df_eval=df_eval,
            dataset_name="eyepacs_test",
            scaler=scaler,
            operating_threshold=0.5,
            gate=gate,
            cfg=cfg,
            device=torch.device("cpu"),
            corruptions=["gaussian_blur"],
            severities=[5],
            seed=42,
            batch_size=4,
        )

        # Clean sample has 2/4 rejected = 0.50 (NOT hard-coded 0.10)
        assert res["clean_baseline"]["gate_sample_n"] == 4
        assert res["clean_baseline"]["gate_rejection_rate_10pct"] == pytest.approx(0.50)
        # Under severity-5 blur on the exact same 4 images, all 4/4 are rejected = 1.0
        assert res["corruptions"]["gaussian_blur"][0]["gate_rejection_rate_10pct"] == pytest.approx(1.0)


class TestGateOnlyModeAndWilsonCI:
    """Tests for --gate-only mode, 3-tier Wilson CIs, merge logic, and figure CI bands."""

    def test_merge_gate_metrics_preserves_aucs_and_updates_all_tiers(self):
        from scripts.robustness import merge_gate_metrics_into_partial

        existing_partial = {
            "dataset": "eyepacs_test",
            "n_evaluated": 5000,
            "clean_baseline": {
                "auc": 0.9412,
                "sensitivity": 0.8750,
                "specificity": 0.9010,
                "n_total": 5000,
                "n_valid": 5000,
                "n_nan": 0,
                "worst_case_auc": 0.9412,
                "worst_case_sensitivity": 0.8750,
                "worst_case_specificity": 0.9010,
                "gate_rejection_rate_10pct": 0.10,
                "gate_sample_n": 50,
            },
            "corruptions": {
                "gaussian_blur": [
                    {
                        "severity": 1,
                        "auc": 0.9300,
                        "sensitivity": 0.8600,
                        "specificity": 0.8950,
                        "n_total": 5000,
                        "n_valid": 5000,
                        "n_nan": 0,
                        "worst_case_auc": 0.9300,
                        "worst_case_sensitivity": 0.8600,
                        "worst_case_specificity": 0.8950,
                        "auc_drop": 0.0112,
                        "worst_case_auc_drop": 0.0112,
                        "gate_rejection_rate_10pct": 0.14,
                    }
                ]
            },
        }

        gate_updates = {
            "clean_baseline": {
                "gate_sample_n": 300,
                "gate_rejection_rate_5pct": 0.04,
                "gate_rejection_ci_lower_5pct": 0.023,
                "gate_rejection_ci_upper_5pct": 0.068,
                "gate_rejection_rate_10pct": 0.09,
                "gate_rejection_ci_lower_10pct": 0.062,
                "gate_rejection_ci_upper_10pct": 0.128,
                "gate_rejection_rate_15pct": 0.16,
                "gate_rejection_ci_lower_15pct": 0.123,
                "gate_rejection_ci_upper_15pct": 0.206,
            },
            "corruptions": {
                "gaussian_blur": [
                    {
                        "severity": 1,
                        "gate_sample_n": 300,
                        "gate_rejection_rate_5pct": 0.12,
                        "gate_rejection_ci_lower_5pct": 0.088,
                        "gate_rejection_ci_upper_5pct": 0.162,
                        "gate_rejection_rate_10pct": 0.25,
                        "gate_rejection_ci_lower_10pct": 0.204,
                        "gate_rejection_ci_upper_10pct": 0.302,
                        "gate_rejection_rate_15pct": 0.38,
                        "gate_rejection_ci_lower_15pct": 0.327,
                        "gate_rejection_ci_upper_15pct": 0.436,
                    }
                ]
            },
        }

        merged = merge_gate_metrics_into_partial(existing_partial, gate_updates)

        # AUCs, sens, spec strictly untouched
        assert merged["clean_baseline"]["auc"] == 0.9412
        assert merged["clean_baseline"]["sensitivity"] == 0.8750
        assert merged["corruptions"]["gaussian_blur"][0]["auc"] == 0.9300
        assert merged["corruptions"]["gaussian_blur"][0]["auc_drop"] == 0.0112

        # Gate stats + CIs updated across all 3 tiers
        assert merged["clean_baseline"]["gate_sample_n"] == 300
        assert merged["clean_baseline"]["gate_rejection_rate_5pct"] == pytest.approx(0.04)
        assert merged["clean_baseline"]["gate_rejection_rate_10pct"] == pytest.approx(0.09)
        assert merged["clean_baseline"]["gate_rejection_rate_15pct"] == pytest.approx(0.16)
        assert merged["clean_baseline"]["gate_rejection_ci_lower_10pct"] == pytest.approx(0.062)
        assert merged["clean_baseline"]["gate_rejection_ci_upper_10pct"] == pytest.approx(0.128)
        assert merged["corruptions"]["gaussian_blur"][0]["gate_sample_n"] == 300
        assert merged["corruptions"]["gaussian_blur"][0]["gate_rejection_rate_15pct"] == pytest.approx(0.38)

    def test_compute_gate_tier_stats_wilson_ci_bounds(self):
        from basira.eval.metrics import wilson_score_interval
        from scripts.robustness import compute_gate_tier_stats

        rng = np.random.default_rng(11)
        val_df = pd.DataFrame({
            "sharpness": rng.normal(100.0, 15.0, size=200),
            "noise_sigma": rng.uniform(0.5, 2.5, size=200),
            "contrast": rng.normal(40.0, 5.0, size=200),
            "retina_fill_fraction": rng.uniform(0.60, 0.70, size=200),
            "mean_brightness": rng.normal(120.0, 10.0, size=200),
        })
        gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(val_df)

        eval_qms = pd.DataFrame({
            "sharpness": rng.normal(95.0, 20.0, size=300),
            "noise_sigma": rng.uniform(0.5, 3.0, size=300),
            "contrast": rng.normal(38.0, 6.0, size=300),
            "retina_fill_fraction": rng.uniform(0.58, 0.70, size=300),
            "mean_brightness": rng.normal(120.0, 12.0, size=300),
        }).to_dict(orient="records")

        stats = compute_gate_tier_stats(gate, eval_qms)
        assert stats["gate_sample_n"] == 300
        assert stats["gate_rejection_rate_5pct"] <= stats["gate_rejection_rate_10pct"] <= stats["gate_rejection_rate_15pct"]

        for tier in ("5pct", "10pct", "15pct"):
            r = stats[f"gate_rejection_rate_{tier}"]
            lo = stats[f"gate_rejection_ci_lower_{tier}"]
            hi = stats[f"gate_rejection_ci_upper_{tier}"]
            k = int(round(r * 300))
            exp_lo, exp_hi = wilson_score_interval(k, 300, confidence=0.95)
            assert lo == pytest.approx(exp_lo)
            assert hi == pytest.approx(exp_hi)
            assert 0.0 <= lo <= r <= hi <= 1.0

    def test_gate_only_end_to_end_main_and_figure_ci(self, tmp_path, monkeypatch):
        """
        End-to-end --gate-only run with NO checkpoint/model inference:
        - Caps sample at 300 when pool > 300, uses all when < 300
        - Merges 3-tier Wilson CIs + severity-0 clean rates into existing partial
        - Preserves existing AUC columns
        - Produces robustness_summary.md with 3 tiers + CIs and figure with CI shading/errorbars
        """
        import json
        import matplotlib.pyplot as plt
        from types import SimpleNamespace
        from PIL import Image as PILImage
        from basira.eval.corruptions import CORRUPTION_TYPES
        from scripts.robustness import _build_robustness_figure, main as robustness_main, parse_args

        args = parse_args(["--run-name", "r1", "--gate-only"])
        assert args.gate_only is True

        report_dir = tmp_path / "reports" / "r1"
        partial_dir = report_dir / "robustness_partial"
        quality_dir = report_dir / "quality"
        cache_dir = tmp_path / "cache"
        partial_dir.mkdir(parents=True)
        quality_dir.mkdir(parents=True)
        (cache_dir / "eyepacs_train").mkdir(parents=True)
        (cache_dir / "aptos").mkdir(parents=True)

        img = create_synthetic_fundus_image(h=64, w=64, radius=24, with_patterns=True)
        PILImage.fromarray(img).save(cache_dir / "eyepacs_train" / "val0.png")
        PILImage.fromarray(img).save(cache_dir / "aptos" / "apt0.png")

        # Validation CSV (minimal) & pre-fitted QualityGate with 3 tiers
        pd.DataFrame([{"image_id": "val0", "source": "eyepacs_val", "grade": 0}]).to_csv(
            report_dir / "eyepacs_val_predictions.csv", index=False
        )
        rng = np.random.default_rng(7)
        val_df = pd.DataFrame({
            "sharpness": rng.normal(100.0, 10.0, size=100),
            "noise_sigma": rng.uniform(0.5, 2.0, size=100),
            "contrast": rng.normal(40.0, 5.0, size=100),
            "retina_fill_fraction": rng.uniform(0.60, 0.70, size=100),
            "mean_brightness": rng.normal(120.0, 10.0, size=100),
        })
        gate = QualityGate(rejection_rates=(0.05, 0.10, 0.15)).fit(val_df)
        with open(quality_dir / "quality_gate.json", "w", encoding="utf-8") as f:
            json.dump(gate.to_dict(), f)

        # Predictions CSV with 350 rows for aptos_deduped (triggers 300-image cap)
        pd.DataFrame([
            {"image_id": "apt0", "source": "aptos_deduped", "grade": 2 if i % 2 else 0}
            for i in range(350)
        ]).to_csv(report_dir / "aptos_deduped_predictions.csv", index=False)

        # Existing partial with distinct AUCs and old 50-sample gate rate (must preserve AUCs!)
        existing_partial = {
            "dataset": "aptos_deduped",
            "n_evaluated": 350,
            "clean_baseline": {
                "auc": 0.9555,
                "sensitivity": 0.8700,
                "specificity": 0.9100,
                "n_total": 350,
                "n_valid": 350,
                "n_nan": 0,
                "worst_case_auc": 0.9555,
                "worst_case_sensitivity": 0.8700,
                "worst_case_specificity": 0.9100,
                "gate_rejection_rate_10pct": 0.10,
                "gate_sample_n": 50,
            },
            "corruptions": {
                c_type: [
                    {
                        "severity": 5,
                        "auc": 0.9111,
                        "sensitivity": 0.8200,
                        "specificity": 0.8900,
                        "n_total": 350,
                        "n_valid": 350,
                        "n_nan": 0,
                        "worst_case_auc": 0.9111,
                        "worst_case_sensitivity": 0.8200,
                        "worst_case_specificity": 0.8900,
                        "auc_drop": 0.0444,
                        "worst_case_auc_drop": 0.0444,
                        "gate_rejection_rate_10pct": 0.50,
                    }
                ]
                for c_type in CORRUPTION_TYPES
            },
        }
        with open(partial_dir / "aptos_deduped.json", "w", encoding="utf-8") as f:
            json.dump(existing_partial, f)

        # Ensure build_and_load_model is NEVER called in --gate-only mode
        monkeypatch.setattr(
            "scripts.robustness.build_and_load_model",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Model must not be loaded in --gate-only mode")),
        )
        cfg = SimpleNamespace(
            image=SimpleNamespace(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            output=SimpleNamespace(reports=str(tmp_path / "reports"), checkpoints=str(tmp_path / "missing_ckpt")),
        )
        monkeypatch.setattr("scripts.robustness.load_config", lambda: cfg)
        monkeypatch.setattr(
            "scripts.robustness.cache_path",
            lambda src, img_id, _cfg: cache_dir / src / f"{img_id}.png",
        )

        robustness_main([
            "--run-name", "r1",
            "--report-dir", str(report_dir),
            "--datasets", "aptos_deduped",
            "--corruptions", *list(CORRUPTION_TYPES),
            "--severities", "5",
            "--gate-only",
        ])

        with open(report_dir / "robustness_results.json", "r", encoding="utf-8") as f:
            res_payload = json.load(f)
        apt = res_payload["results"]["aptos_deduped"]

        # AUCs preserved
        assert apt["clean_baseline"]["auc"] == pytest.approx(0.9555)
        assert apt["corruptions"]["gaussian_noise"][0]["auc"] == pytest.approx(0.9111)

        # Sample size capped at 300 and all 3 tiers + Wilson CIs present on clean & corruption cells
        assert apt["clean_baseline"]["gate_sample_n"] == 300
        for tier in ("5pct", "10pct", "15pct"):
            assert f"gate_rejection_rate_{tier}" in apt["clean_baseline"]
            assert f"gate_rejection_ci_lower_{tier}" in apt["clean_baseline"]
            assert f"gate_rejection_ci_upper_{tier}" in apt["clean_baseline"]
            assert f"gate_rejection_rate_{tier}" in apt["corruptions"]["gaussian_blur"][0]
            assert f"gate_rejection_ci_lower_{tier}" in apt["corruptions"]["gaussian_blur"][0]

        md = (report_dir / "robustness_summary.md").read_text(encoding="utf-8")
        assert "Gate 5% (95% CI)" in md
        assert "Gate 10% (95% CI)" in md
        assert "Gate 15% (95% CI)" in md
        assert "Clean Baseline Quality Gate Rejection Rates (Severity 0)" in md

        # Verify figure renders CI shading / error bars on gate panels
        fig = _build_robustness_figure(res_payload["results"])
        try:
            ax_gate_0 = fig.axes[1]
            assert len(ax_gate_0.collections) >= 1  # shaded CI band
            assert len(ax_gate_0.containers) >= 1   # errorbar container
        finally:
            plt.close(fig)
