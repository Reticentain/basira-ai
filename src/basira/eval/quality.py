"""
src/basira/eval/quality.py
==========================
Image quality metrics and Quality Gate for fundus image validation.

Computes retina-specific image quality metrics:
  - Sharpness: Variance of Laplacian on the green channel (eroded interior retina).
  - Mean Brightness: Average intensity across retina pixels.
  - Contrast: Standard deviation of luminance across retina pixels.
  - Retina Fill Fraction: Fraction of total image pixels covered by the retina disc.
  - Mean R, G, B & Color Ratios: Quantifying camera color cast and spectral shifts.

Quality Gate:
  Rule-based scoring and rejection thresholds fit EXCLUSIVELY on EyePACS VAL.
  Evaluates coverage vs. diagnostic performance trade-offs on test sets.
"""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes

from basira.eval.metrics import compute_auc


_IMMERKAER_KERNEL = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
    dtype=np.float64,
)


def compute_noise_sigma(g_channel: np.ndarray, eval_mask: np.ndarray) -> float:
    """
    Estimate additive sensor noise sigma on the green channel inside eval_mask
    using the MAD of Immerkaer's 3x3 high-pass noise operator.

    Higher for noisy images; not increased by blur.
    """
    if not np.any(eval_mask):
        return 0.0
    resp = cv2.filter2D(g_channel.astype(np.float64), cv2.CV_64F, _IMMERKAER_KERNEL)
    vals = resp[eval_mask]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    # Scale MAD -> std (1/0.67448975) and normalize by sqrt(sum(k^2)) = 6.0
    return float((mad / 0.67448975) / 6.0)


def compute_image_quality_metrics(
    img_rgb: np.ndarray,
    fill_holes: bool = True,
) -> dict[str, float]:
    """
    Compute comprehensive quality metrics on a single fundus image (H, W, 3).
    Metrics are computed strictly over retina pixels.

    Parameters
    ----------
    img_rgb : np.ndarray
        uint8 RGB image of shape (H, W, 3).
    fill_holes : bool, default True
        Whether to fill interior holes in the retina mask before analysis.

    Returns
    -------
    dict[str, float]
        Dictionary of computed quality metrics.
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB image, got shape {img_rgb.shape}")

    h, w = img_rgb.shape[:2]
    total_pixels = h * w

    # 1. Retina mask
    retina_mask = np.any(img_rgb > 0, axis=-1)
    if fill_holes and np.any(retina_mask):
        try:
            retina_mask = binary_fill_holes(retina_mask)
        except Exception:
            pass

    retina_pixel_count = int(np.sum(retina_mask))
    fill_fraction = float(retina_pixel_count / total_pixels) if total_pixels > 0 else 0.0

    if retina_pixel_count == 0:
        return {
            "sharpness": 0.0,
            "noise_sigma": 0.0,
            "mean_brightness": 0.0,
            "contrast": 0.0,
            "retina_fill_fraction": 0.0,
            "corner_black_fraction": 1.0,
            "mean_r": 0.0,
            "mean_g": 0.0,
            "mean_b": 0.0,
            "rg_ratio": 1.0,
            "rb_ratio": 1.0,
            "gb_ratio": 1.0,
        }

    # 2. Extract retina pixel RGB values
    retina_pixels_rgb = img_rgb[retina_mask].astype(np.float64)

    # 3. Sharpness & Noise: Laplacian variance and Immerkaer noise sigma on green channel
    # To prevent the artificial outer circular boundary from inflating sharpness/noise,
    # erode the retina mask slightly to analyze the interior retinal tissue.
    g_channel = img_rgb[:, :, 1].astype(np.float64)
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner_mask = cv2.erode(retina_mask.astype(np.uint8), erode_k) > 0

    eval_mask = inner_mask if np.sum(inner_mask) > 50 else retina_mask
    lap = cv2.Laplacian(g_channel, cv2.CV_64F, ksize=3)
    sharpness = float(np.var(lap[eval_mask]))
    noise_sigma = compute_noise_sigma(g_channel, eval_mask)

    # 4. Mean Brightness (average across R, G, B on retina)
    mean_brightness = float(np.mean(retina_pixels_rgb))

    # 5. Contrast: Standard deviation of luminance on retina
    luminance = (
        0.299 * retina_pixels_rgb[:, 0]
        + 0.587 * retina_pixels_rgb[:, 1]
        + 0.114 * retina_pixels_rgb[:, 2]
    )
    contrast = float(np.std(luminance))

    # 6. Mean R, G, B & Color Cast Ratios
    mean_r = float(np.mean(retina_pixels_rgb[:, 0]))
    mean_g = float(np.mean(retina_pixels_rgb[:, 1]))
    mean_b = float(np.mean(retina_pixels_rgb[:, 2]))

    rg_ratio = float(mean_r / (mean_g + 1e-6))
    rb_ratio = float(mean_r / (mean_b + 1e-6))
    gb_ratio = float(mean_g / (mean_b + 1e-6))

    # 7. Corner blackness fraction (circular fundus discs have zeroed corners)
    ck = max(4, min(h, w) // 16)
    corners = np.concatenate([
        img_rgb[:ck, :ck].reshape(-1, 3),
        img_rgb[:ck, w - ck :].reshape(-1, 3),
        img_rgb[h - ck :, :ck].reshape(-1, 3),
        img_rgb[h - ck :, w - ck :].reshape(-1, 3),
    ], axis=0)
    corner_black_fraction = float(np.mean(~np.any(corners > 0, axis=-1)))

    return {
        "sharpness": sharpness,
        "noise_sigma": noise_sigma,
        "mean_brightness": mean_brightness,
        "contrast": contrast,
        "retina_fill_fraction": fill_fraction,
        "corner_black_fraction": corner_black_fraction,
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        "rg_ratio": rg_ratio,
        "rb_ratio": rb_ratio,
        "gb_ratio": gb_ratio,
    }


class QualityGate:
    """
    Rule-based Quality Gate for screening out ungradable/degraded fundus images.

    CRITICAL RULE:
      All gate thresholds and normalization statistics are fit strictly on
      EyePACS VAL. Test sets are strictly evaluated using frozen thresholds.

    Score Formulation:
      Composite Quality Score Q combines:
        - log-sharpness (higher is better)
        - contrast (higher is better)
        - retina fill fraction (higher is better)
        - brightness deviation penalty (|B - median_B|)
    """

    def __init__(self, rejection_rates: tuple[float, ...] = (0.05, 0.10, 0.15)) -> None:
        self.rejection_rates = rejection_rates
        self.thresholds: dict[str, float] = {}  # e.g. "reject_5%": score_thresh
        self.noise_thresholds: dict[str, float] = {}  # e.g. "reject_5%": noise_sigma_thresh
        self.stats: dict[str, float] = {}
        self.is_fitted: bool = False

    def compute_composite_score(self, df_metrics: pd.DataFrame) -> np.ndarray:
        """Calculate composite quality score for a dataframe of quality metrics."""
        if not self.is_fitted:
            raise RuntimeError("QualityGate must be fit on validation data before scoring.")

        # Log-sharpness
        log_sharp = np.log1p(df_metrics["sharpness"].values)
        z_sharp = (log_sharp - self.stats["sharp_mean"]) / (self.stats["sharp_std"] + 1e-6)

        # Contrast
        contrast = df_metrics["contrast"].values
        z_contrast = (contrast - self.stats["contrast_mean"]) / (self.stats["contrast_std"] + 1e-6)

        # Fill fraction
        fill = df_metrics["retina_fill_fraction"].values
        z_fill = (fill - self.stats["fill_mean"]) / (self.stats["fill_std"] + 1e-6)

        # Brightness deviation penalty (symmetric penalty for under/over-exposure)
        bright = df_metrics["mean_brightness"].values
        bright_dev = np.abs(bright - self.stats["bright_median"])
        z_bright = - (bright_dev / (self.stats["bright_std"] + 1e-6))

        # Composite score
        q_score = z_sharp + 1.2 * z_contrast + 0.8 * z_fill + 1.0 * z_bright
        return q_score

    def fit(self, val_df: pd.DataFrame) -> QualityGate:
        """
        Fit normalization statistics and rejection thresholds on EyePACS VAL only.

        Parameters
        ----------
        val_df : pd.DataFrame
            DataFrame containing quality metrics from EyePACS VAL.
        """
        log_sharp = np.log1p(val_df["sharpness"].values)
        contrast = val_df["contrast"].values
        fill = val_df["retina_fill_fraction"].values
        bright = val_df["mean_brightness"].values

        self.stats = {
            "sharp_mean": float(np.mean(log_sharp)),
            "sharp_std": float(np.std(log_sharp)),
            "contrast_mean": float(np.mean(contrast)),
            "contrast_std": float(np.std(contrast)),
            "fill_mean": float(np.mean(fill)),
            "fill_std": float(np.std(fill)),
            "bright_median": float(np.median(bright)),
            "bright_std": float(np.std(bright)),
        }
        self.is_fitted = True

        # Compute composite quality score on validation set
        val_q = self.compute_composite_score(val_df)

        # Determine rejection thresholds for specified rates (e.g. bottom 5%, 10%, 15%)
        self.thresholds = {}
        self.noise_thresholds = {}
        has_noise = "noise_sigma" in val_df.columns
        val_noise = val_df["noise_sigma"].values if has_noise else None

        for rate in self.rejection_rates:
            pct = rate * 100.0
            thresh = float(np.percentile(val_q, pct))
            rate_key = f"reject_{int(round(pct))}%"
            self.thresholds[rate_key] = thresh
            if has_noise and val_noise is not None:
                # Upper-tail percentile at the same rejection rate on EyePACS VAL only
                self.noise_thresholds[rate_key] = float(np.percentile(val_noise, 100.0 - pct))

        return self

    def _rejection_mask(
        self,
        q_scores: np.ndarray,
        df_metrics: pd.DataFrame,
        rate_key: str,
    ) -> np.ndarray:
        """Compute boolean rejection mask combining composite score and noise threshold."""
        rejected = q_scores < self.thresholds[rate_key]
        if rate_key in self.noise_thresholds and "noise_sigma" in df_metrics.columns:
            rejected = rejected | (df_metrics["noise_sigma"].values > self.noise_thresholds[rate_key])
        return rejected

    def predict(self, df_metrics: pd.DataFrame) -> dict[str, np.ndarray]:
        """
        Predict rejection decisions for each target rate.

        Returns
        -------
        dict[str, np.ndarray of bool]
            Boolean array per rate (True = Rejected, False = Accepted).
        """
        q_scores = self.compute_composite_score(df_metrics)
        decisions: dict[str, np.ndarray] = {"quality_score": q_scores}

        for rate_key in self.thresholds:
            decisions[f"is_{rate_key}"] = self._rejection_mask(q_scores, df_metrics, rate_key)

        return decisions

    def evaluate_coverage(
        self,
        df_metrics_with_preds: pd.DataFrame,
        operating_threshold: float = 0.2785,
    ) -> dict[str, Any]:
        """
        Evaluate performance across accepted images vs. all images for each rejection threshold.

        Parameters
        ----------
        df_metrics_with_preds : pd.DataFrame
            DataFrame with 'grade', 'calibrated_prob', and quality metrics.
        operating_threshold : float
            Decision threshold for binary referable DR.

        Returns
        -------
        dict[str, Any]
            Performance metrics table per coverage tier.
        """
        y_true = (df_metrics_with_preds["grade"].values >= 2).astype(int)
        probs = df_metrics_with_preds["calibrated_prob"].values
        n_total = len(y_true)

        decisions = self.predict(df_metrics_with_preds)
        q_scores = decisions["quality_score"]

        # 1. Baseline: All images (100% coverage)
        auc_all = compute_auc(y_true, probs)
        preds_all = (probs >= operating_threshold).astype(int)
        tp_all = int(np.sum((y_true == 1) & (preds_all == 1)))
        fp_all = int(np.sum((y_true == 0) & (preds_all == 1)))
        tn_all = int(np.sum((y_true == 0) & (preds_all == 0)))
        fn_all = int(np.sum((y_true == 1) & (preds_all == 0)))

        sens_all = float(tp_all / (tp_all + fn_all)) if (tp_all + fn_all) > 0 else 0.0
        spec_all = float(tn_all / (tn_all + fp_all)) if (tn_all + fp_all) > 0 else 0.0

        results: dict[str, Any] = {
            "all_images": {
                "coverage_pct": 100.0,
                "rejection_rate_pct": 0.0,
                "n_evaluated": n_total,
                "n_rejected": 0,
                "auc": float(auc_all),
                "sensitivity": sens_all,
                "specificity": spec_all,
                "tp": tp_all,
                "fp": fp_all,
                "tn": tn_all,
                "fn": fn_all,
            },
            "tiers": {},
        }

        for rate_key, thresh in self.thresholds.items():
            is_rejected = self._rejection_mask(q_scores, df_metrics_with_preds, rate_key)
            is_accepted = ~is_rejected

            n_acc = int(np.sum(is_accepted))
            n_rej = int(np.sum(is_rejected))
            cov_pct = float((n_acc / n_total) * 100.0) if n_total > 0 else 0.0
            rej_pct = float((n_rej / n_total) * 100.0) if n_total > 0 else 0.0

            if n_acc >= 10 and len(np.unique(y_true[is_accepted])) >= 2:
                auc_acc = float(compute_auc(y_true[is_accepted], probs[is_accepted]))
            else:
                auc_acc = float("nan")

            preds_acc = (probs[is_accepted] >= operating_threshold).astype(int)
            y_acc = y_true[is_accepted]

            tp_acc = int(np.sum((y_acc == 1) & (preds_acc == 1)))
            fp_acc = int(np.sum((y_acc == 0) & (preds_acc == 1)))
            tn_acc = int(np.sum((y_acc == 0) & (preds_acc == 0)))
            fn_acc = int(np.sum((y_acc == 1) & (preds_acc == 0)))

            sens_acc = float(tp_acc / (tp_acc + fn_acc)) if (tp_acc + fn_acc) > 0 else 0.0
            spec_acc = float(tn_acc / (tn_acc + fp_acc)) if (tn_acc + fp_acc) > 0 else 0.0

            # Count errors in rejected subset
            preds_rej = (probs[is_rejected] >= operating_threshold).astype(int)
            y_rej = y_true[is_rejected]
            fn_filtered = int(np.sum((y_rej == 1) & (preds_rej == 0)))
            fp_filtered = int(np.sum((y_rej == 0) & (preds_rej == 1)))

            results["tiers"][rate_key] = {
                "threshold": float(thresh),
                "coverage_pct": cov_pct,
                "rejection_rate_pct": rej_pct,
                "n_evaluated": n_acc,
                "n_rejected": n_rej,
                "auc": auc_acc,
                "sensitivity": sens_acc,
                "specificity": spec_acc,
                "tp": tp_acc,
                "fp": fp_acc,
                "tn": tn_acc,
                "fn": fn_acc,
                "fn_filtered_out": fn_filtered,
                "fp_filtered_out": fp_filtered,
            }

        return results

    def to_dict(self) -> dict[str, Any]:
        """Serialize QualityGate parameters for persistent storage."""
        return {
            "rejection_rates": list(self.rejection_rates),
            "thresholds": self.thresholds,
            "noise_thresholds": self.noise_thresholds,
            "stats": self.stats,
            "is_fitted": self.is_fitted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QualityGate:
        """Instantiate QualityGate from serialized dictionary."""
        gate = cls(rejection_rates=tuple(data.get("rejection_rates", [0.05, 0.10, 0.15])))
        gate.thresholds = data.get("thresholds", {})
        gate.noise_thresholds = data.get("noise_thresholds", {})
        gate.stats = data.get("stats", {})
        gate.is_fitted = data.get("is_fitted", False)
        return gate


class RetinalImageCheck:
    """
    Separate non-retinal image check (fitted strictly on eyepacs_val only).
    Distinguishes fundus discs from arbitrary non-retinal photos, gradients, text,
    noise, or flat frames without modifying QualityGate thresholds.
    """

    def __init__(self) -> None:
        self.bounds: dict[str, float] = {}
        self.bound_provenance: dict[str, str] = {}
        self.relax_level: int = 0
        self.is_fitted: bool = False

    def fit(self, val_df: pd.DataFrame, relax_level: int = 0) -> RetinalImageCheck:
        """
        Fit retinal domain bounds strictly on eyepacs_val metrics.

        Parameters
        ----------
        val_df : pd.DataFrame
            Quality metrics computed strictly on eyepacs_val.
        relax_level : int, default 0
            0 = baseline (0.5%-99.5% percentiles with tight margins),
            1 = relaxed (0.1%-99.9% percentiles with wider margins on eyepacs_val only),
            2 = wide (0.0%-100.0% min/max with wider margins on eyepacs_val only).
        """
        fill = val_df["retina_fill_fraction"].values
        rg = val_df["rg_ratio"].values
        rb = val_df["rb_ratio"].values
        bright = val_df["mean_brightness"].values

        if relax_level <= 0:
            p_lo, p_hi = 0.5, 99.5
            fill_lo_margin, fill_hi_margin = 0.90, 1.05
            fill_floor, fill_ceil = 0.25, 0.94
            color_lo_margin, color_hi_margin = 0.95, 1.05
            rg_floor, rb_floor = 1.02, 1.05
            bright_margin, bright_floor = 0.50, 5.0
            corner_margin, corner_floor, corner_ceil = 0.85, 0.40, 0.85
        elif relax_level == 1:
            p_lo, p_hi = 0.1, 99.9
            fill_lo_margin, fill_hi_margin = 0.85, 1.10
            fill_floor, fill_ceil = 0.20, 0.96
            color_lo_margin, color_hi_margin = 0.90, 1.10
            rg_floor, rb_floor = 1.00, 1.02
            bright_margin, bright_floor = 0.40, 3.0
            corner_margin, corner_floor, corner_ceil = 0.65, 0.25, 0.60
        else:
            p_lo, p_hi = 0.0, 100.0
            fill_lo_margin, fill_hi_margin = 0.80, 1.15
            fill_floor, fill_ceil = 0.15, 0.98
            color_lo_margin, color_hi_margin = 0.85, 1.15
            rg_floor, rb_floor = 0.98, 1.00
            bright_margin, bright_floor = 0.30, 2.0
            corner_margin, corner_floor, corner_ceil = 0.50, 0.15, 0.45

        fill_lo = max(fill_floor, float(np.percentile(fill, p_lo)) * fill_lo_margin)
        fill_hi = min(fill_ceil, float(np.percentile(fill, p_hi)) * fill_hi_margin)
        if fill_hi <= fill_lo:
            fill_hi = fill_ceil

        rg_lo = max(rg_floor, float(np.percentile(rg, p_lo)) * color_lo_margin)
        rg_hi = float(np.percentile(rg, p_hi)) * color_hi_margin
        rb_lo = max(rb_floor, float(np.percentile(rb, p_lo)) * color_lo_margin)
        rb_hi = float(np.percentile(rb, p_hi)) * color_hi_margin
        min_bright = max(bright_floor, float(np.percentile(bright, p_lo)) * bright_margin)

        has_corner = "corner_black_fraction" in val_df.columns
        if has_corner:
            min_corner = max(
                corner_floor,
                min(corner_ceil, float(np.percentile(val_df["corner_black_fraction"].values, p_lo)) * corner_margin),
            )
        else:
            min_corner = 0.50 if relax_level <= 0 else corner_floor

        self.bounds = {
            "fill_min": fill_lo,
            "fill_max": fill_hi,
            "rg_min": rg_lo,
            "rg_max": rg_hi,
            "rb_min": rb_lo,
            "rb_max": rb_hi,
            "min_brightness": min_bright,
            "min_corner_black": min_corner,
        }
        self.bound_provenance = {
            "fill_min": f"max({fill_floor:.2f}, p{p_lo}(eyepacs_val) * {fill_lo_margin:.2f}) — reject tiny/empty crops",
            "fill_max": f"min({fill_ceil:.2f}, p{p_hi}(eyepacs_val) * {fill_hi_margin:.2f}) — reject full-frame rectangular photos without circular disc",
            "rg_min": f"max({rg_floor:.2f}, p{p_lo}(eyepacs_val) * {color_lo_margin:.2f}) — retina has warm red > green dominance",
            "rg_max": f"p{p_hi}(eyepacs_val) * {color_hi_margin:.2f} — reject extreme monochromatic red artifacts",
            "rb_min": f"max({rb_floor:.2f}, p{p_lo}(eyepacs_val) * {color_lo_margin:.2f}) — retina has strong red > blue dominance",
            "rb_max": f"p{p_hi}(eyepacs_val) * {color_hi_margin:.2f} — reject extreme blue-deficient artifacts",
            "min_brightness": f"max({bright_floor:.1f}, p{p_lo}(eyepacs_val) * {bright_margin:.2f}) — reject flat black / severely underexposed frames",
            "min_corner_black": (
                f"clamp(p{p_lo}(eyepacs_val) * {corner_margin:.2f}, [{corner_floor:.2f}, {corner_ceil:.2f}]) — circular fundus discs have dark corners"
                if has_corner
                else f"hand-set fallback {min_corner:.2f} (corner_black_fraction absent in CSV)"
            ),
        }
        self.relax_level = int(relax_level)
        self.is_fitted = True
        return self

    def check_single(self, metrics: dict[str, float]) -> dict[str, Any]:
        """Return non-retinal check decision for a single image's quality metrics."""
        if not self.is_fitted:
            raise RuntimeError("RetinalImageCheck must be fit on eyepacs_val before checking images.")

        b = self.bounds
        reasons: list[str] = []
        fill = float(metrics.get("retina_fill_fraction", 0.0))
        bright = float(metrics.get("mean_brightness", 0.0))
        rg = float(metrics.get("rg_ratio", 1.0))
        rb = float(metrics.get("rb_ratio", 1.0))
        corner_blk = float(metrics.get("corner_black_fraction", 1.0))

        if fill < b["fill_min"] or fill > b["fill_max"]:
            reasons.append("retina_fill_fraction")
        if bright < b["min_brightness"]:
            reasons.append("mean_brightness")
        if rg < b["rg_min"] or rg > b["rg_max"]:
            reasons.append("rg_ratio")
        if rb < b["rb_min"] or rb > b["rb_max"]:
            reasons.append("rb_ratio")
        if corner_blk < b["min_corner_black"]:
            reasons.append("corner_black_fraction")

        rejected = len(reasons) > 0
        return {
            "is_retinal": not rejected,
            "rejected": rejected,
            "message": "Not a retinal image" if rejected else "Retinal image OK",
            "reasons": reasons,
        }

    def predict(self, df_metrics: pd.DataFrame) -> np.ndarray:
        """Return boolean array (True = rejected / Not a retinal image)."""
        return np.array(
            [self.check_single(row.to_dict())["rejected"] for _, row in df_metrics.iterrows()],
            dtype=bool,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bounds": dict(self.bounds),
            "bound_provenance": dict(self.bound_provenance),
            "relax_level": int(self.relax_level),
            "is_fitted": self.is_fitted,
            "message": "Not a retinal image",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetinalImageCheck:
        obj = cls()
        obj.bounds = dict(data.get("bounds", {}))
        obj.bound_provenance = dict(data.get("bound_provenance", {}))
        obj.relax_level = int(data.get("relax_level", 0))
        obj.is_fitted = bool(data.get("is_fitted", False))
        return obj


def global_avg_pool_features(features: np.ndarray) -> np.ndarray:
    """
    Global-average-pool spatial feature maps `(N, C, H, W)` or `(C, H, W)`
    into `(N, C)` or `(C,)` vectors.
    """
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim == 4:
        return np.mean(arr, axis=(2, 3))
    if arr.ndim == 3:
        return np.mean(arr, axis=(1, 2))
    if arr.ndim in (1, 2):
        return arr
    raise ValueError(f"Expected 1D-4D feature array, got shape {arr.shape}")


class FeatureOODDetector:
    """
    Stage-2 feature-based out-of-distribution (OOD) check for retinal images.
    Fits mean, PCA subspace (~64 components), and regularised diagonal covariance
    on pooled `last_features` from `eyepacs_val` ONLY, rejecting images whose
    Mahalanobis distance exceeds the 99.5th percentile of `eyepacs_val`.
    """

    def __init__(
        self,
        n_components: int = 64,
        reg_eps: float = 1e-4,
        percentile: float = 99.5,
    ) -> None:
        self.n_components = int(n_components)
        self.reg_eps = float(reg_eps)
        self.percentile = float(percentile)
        self.target_in_domain_frr = float((100.0 - self.percentile) / 100.0)
        self.feature_dim: int = 0
        self.mean: Optional[np.ndarray] = None
        self.pca_components: Optional[np.ndarray] = None  # (k, C)
        self.eigenvalues: Optional[np.ndarray] = None  # (k,)
        self.threshold: float = 0.0
        self.is_fitted: bool = False

    def fit(self, pooled_features: np.ndarray) -> FeatureOODDetector:
        """Fit mean, PCA components, eigenvalues, and 99.5th percentile threshold on eyepacs_val only."""
        x = np.asarray(pooled_features, dtype=np.float64)
        if x.ndim == 4 or x.ndim == 3:
            x = global_avg_pool_features(x)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError(f"Expected 2D (N>=2, C) pooled features, got shape {x.shape}")

        n_samples, n_features = x.shape
        self.feature_dim = int(n_features)
        self.mean = np.mean(x, axis=0)
        centered = x - self.mean

        # SVD on centered features: centered = U @ diag(S) @ Vt
        _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.n_components, n_samples - 1, n_features, vt.shape[0])
        if k < 1:
            k = 1
        self.n_components = int(k)
        self.pca_components = vt[:k].astype(np.float64)
        self.eigenvalues = ((s_vals[:k] ** 2) / max(1, n_samples - 1)).astype(np.float64)
        self.is_fitted = True

        val_dists = self.score(x)
        self.threshold = float(np.percentile(val_dists, self.percentile))
        return self

    def score(self, pooled_features: np.ndarray) -> np.ndarray:
        """Compute regularised PCA-subspace Mahalanobis distance for `(N, C)` or `(C,)` features."""
        if not self.is_fitted or self.mean is None or self.pca_components is None or self.eigenvalues is None:
            raise RuntimeError("FeatureOODDetector must be fitted on eyepacs_val before scoring.")

        x = np.asarray(pooled_features, dtype=np.float64)
        single = x.ndim == 1 or x.ndim == 3
        if x.ndim == 3 or x.ndim == 4:
            x = global_avg_pool_features(x)
        if x.ndim == 1:
            x = x[np.newaxis, :]

        centered = x - self.mean[np.newaxis, :]
        proj = centered @ self.pca_components.T  # (N, k)
        inv_var = 1.0 / (self.eigenvalues + self.reg_eps)
        d2 = np.sum((proj ** 2) * inv_var[np.newaxis, :], axis=1)
        dists = np.sqrt(np.maximum(d2, 0.0))
        return dists[0] if single else dists

    def check_single(self, features: np.ndarray) -> dict[str, Any]:
        """Evaluate Stage-2 OOD check on a single `(C, H, W)` or `(C,)` feature array."""
        dist = float(np.asarray(self.score(features)).reshape(-1)[0])
        rejected = bool(dist > self.threshold)
        return {
            "is_retinal": not rejected,
            "rejected": rejected,
            "distance": dist,
            "threshold": float(self.threshold),
            "message": "Not a retinal image" if rejected else "Retinal image OK",
            "reasons": ["feature_ood"] if rejected else [],
        }

    def predict(self, pooled_features: np.ndarray) -> np.ndarray:
        """Return boolean array (True = rejected as OOD / Not a retinal image)."""
        dists = self.score(pooled_features)
        return np.asarray(dists > self.threshold, dtype=bool)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted or self.mean is None or self.pca_components is None or self.eigenvalues is None:
            return {"is_fitted": False, "message": "Not a retinal image"}
        return {
            "is_fitted": True,
            "fitted_on": "eyepacs_val",
            "n_components": int(self.n_components),
            "feature_dim": int(self.feature_dim),
            "reg_eps": float(self.reg_eps),
            "percentile": float(self.percentile),
            "target_in_domain_frr": float(self.target_in_domain_frr),
            "threshold": round(float(self.threshold), 6),
            "mean": np.round(self.mean, 5).tolist(),
            "pca_components": np.round(self.pca_components, 4).tolist(),
            "eigenvalues": np.round(self.eigenvalues, 5).tolist(),
            "message": "Not a retinal image",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureOODDetector:
        obj = cls(
            n_components=int(data.get("n_components", 64)),
            reg_eps=float(data.get("reg_eps", 1e-4)),
            percentile=float(data.get("percentile", 99.5)),
        )
        obj.feature_dim = int(data.get("feature_dim", 0))
        obj.threshold = float(data.get("threshold", 0.0))
        obj.is_fitted = bool(data.get("is_fitted", False))
        if obj.is_fitted and "mean" in data and "pca_components" in data and "eigenvalues" in data:
            obj.mean = np.asarray(data["mean"], dtype=np.float64)
            obj.pca_components = np.asarray(data["pca_components"], dtype=np.float64)
            obj.eigenvalues = np.asarray(data["eigenvalues"], dtype=np.float64)
        return obj


class FundusFeatureProbe:
    """
    Supervised linear probe (LogisticRegression with class_weight='balanced') on
    pooled 1280-d ONNX `last_features` to distinguish fundus images from non-fundus images.

    Training uses EyePACS train (positives) and Food101/STL-10 train (negatives).
    Threshold tuning uses EyePACS val + held-out Food101/STL-10 test negatives so that
    EyePACS val false-reject rate <= max_val_frr (1%). External clinical datasets
    (APTOS, Messidor-2, IDRiD) and unseen OOD datasets (CIFAR-100, Caltech101) are
    strictly held-out for evaluation only.
    """

    def __init__(self, max_val_frr: float = 0.01) -> None:
        self.max_val_frr = float(max_val_frr)
        self.feature_dim: int = 0
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.threshold: float = 0.5
        self.is_fitted: bool = False

    def fit(
        self,
        pos_features: np.ndarray,
        neg_features: np.ndarray,
        C: float = 1.0,
        max_iter: int = 1000,
        seed: int = 42,
    ) -> FundusFeatureProbe:
        """Train balanced LogisticRegression on pooled (N, C) features."""
        from sklearn.linear_model import LogisticRegression

        x_pos = global_avg_pool_features(pos_features)
        x_neg = global_avg_pool_features(neg_features)
        if x_pos.ndim != 2 or x_neg.ndim != 2 or x_pos.shape[1] != x_neg.shape[1]:
            raise ValueError(f"Mismatched feature shapes: pos={x_pos.shape}, neg={x_neg.shape}")

        X = np.vstack([x_pos, x_neg])
        y = np.concatenate([np.ones(len(x_pos), dtype=np.int64), np.zeros(len(x_neg), dtype=np.int64)])

        clf = LogisticRegression(
            class_weight="balanced",
            C=float(C),
            max_iter=int(max_iter),
            random_state=int(seed),
        )
        clf.fit(X, y)

        self.feature_dim = int(X.shape[1])
        self.weights = clf.coef_[0].astype(np.float64)
        self.bias = float(clf.intercept_[0])
        self.is_fitted = True
        self.threshold = 0.5
        return self

    def tune_threshold(
        self,
        val_pos_features: np.ndarray,
        val_neg_features: Optional[np.ndarray] = None,
        max_val_frr: Optional[float] = None,
    ) -> float:
        """
        Tune decision threshold on eyepacs_val (+ optional held-out negatives)
        so that eyepacs_val FRR <= max_val_frr (default 0.01).
        """
        if not self.is_fitted:
            raise RuntimeError("FundusFeatureProbe must be fitted before tuning threshold.")
        target_frr = float(self.max_val_frr if max_val_frr is None else max_val_frr)
        self.max_val_frr = target_frr

        p_pos = np.asarray(self.predict_proba(val_pos_features), dtype=np.float64)
        # Candidate thresholds from sorted validation fundus probabilities
        sorted_pos = np.sort(p_pos)
        max_allowed_rej = int(np.floor(target_frr * len(sorted_pos)))
        # Any threshold <= sorted_pos[max_allowed_rej] rejects at most max_allowed_rej samples
        upper_bound = float(sorted_pos[min(max_allowed_rej, len(sorted_pos) - 1)])

        if val_neg_features is not None and len(val_neg_features) > 0:
            p_neg = np.asarray(self.predict_proba(val_neg_features), dtype=np.float64)
            candidates = np.unique(np.concatenate([[upper_bound], sorted_pos[: max_allowed_rej + 1]]))
            best_thr = upper_bound
            best_neg_rej = -1.0
            for thr in candidates:
                if thr > upper_bound + 1e-12:
                    continue
                val_frr = float(np.mean(p_pos < thr))
                if val_frr <= target_frr + 1e-12:
                    neg_rej = float(np.mean(p_neg < thr))
                    if neg_rej > best_neg_rej or (abs(neg_rej - best_neg_rej) < 1e-12 and thr > best_thr):
                        best_neg_rej = neg_rej
                        best_thr = float(thr)
            self.threshold = float(best_thr)
        else:
            self.threshold = float(upper_bound)
        return self.threshold

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return P(fundus) in [0, 1] using dot product + bias + sigmoid."""
        if not self.is_fitted or self.weights is None:
            raise RuntimeError("FundusFeatureProbe is not fitted.")
        x = np.asarray(features, dtype=np.float64)
        single = x.ndim == 1 or x.ndim == 3
        if x.ndim == 3 or x.ndim == 4:
            x = global_avg_pool_features(x)
        if x.ndim == 1:
            x = x[np.newaxis, :]
        logits = np.clip(x @ self.weights + self.bias, -60.0, 60.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        return probs[0] if single else probs

    def check_single(self, features: np.ndarray) -> dict[str, Any]:
        """Evaluate supervised probe on a single (C, H, W) or (C,) feature array."""
        prob = float(np.asarray(self.predict_proba(features)).reshape(-1)[0])
        rejected = bool(prob < self.threshold)
        return {
            "is_retinal": not rejected,
            "rejected": rejected,
            "prob": prob,
            "threshold": float(self.threshold),
            "message": "Not a retinal image" if rejected else "Retinal image OK",
            "reasons": ["feature_probe"] if rejected else [],
        }

    def predict(self, pooled_features: np.ndarray) -> np.ndarray:
        """Return boolean array (True = rejected / Not a retinal image)."""
        probs = self.predict_proba(pooled_features)
        return np.asarray(probs < self.threshold, dtype=bool)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted or self.weights is None:
            return {"is_fitted": False, "message": "Not a retinal image"}
        return {
            "is_fitted": True,
            "model_type": "logistic_regression_balanced",
            "fitted_on": "eyepacs_train_vs_food101_stl10_train",
            "threshold_tuned_on": "eyepacs_val_and_food101_stl10_test",
            "max_val_frr": float(self.max_val_frr),
            "feature_dim": int(self.feature_dim),
            "threshold": round(float(self.threshold), 6),
            "bias": round(float(self.bias), 6),
            "weights": np.round(self.weights, 6).tolist(),
            "message": "Not a retinal image",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FundusFeatureProbe:
        obj = cls(max_val_frr=float(data.get("max_val_frr", 0.01)))
        obj.feature_dim = int(data.get("feature_dim", 0))
        obj.bias = float(data.get("bias", 0.0))
        obj.threshold = float(data.get("threshold", 0.5))
        obj.is_fitted = bool(data.get("is_fitted", False))
        if obj.is_fitted and "weights" in data:
            obj.weights = np.asarray(data["weights"], dtype=np.float64)
        return obj
