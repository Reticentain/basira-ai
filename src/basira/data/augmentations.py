"""
src/basira/data/augmentations.py
================================
Mask-preserving training augmentations for ablation experiments:
  - train.aug.colour=on : Stronger ColorJitter + random per-channel colour cast
  - train.aug.robust=on : Random Gaussian noise (std 0-16), blur (sigma 0-2),
                          and JPEG compression (quality 30-95), each with p=0.3.

All augmentations sit between Stage-1 cached PNGs and Stage-2 ImageNet
normalization, run on training data only, and strictly preserve the zeroed
background mask pixels outside the retina disc.
"""

from __future__ import annotations

import io
import random
from typing import Any, Optional

import cv2
import numpy as np
from omegaconf import DictConfig
from PIL import Image
from torchvision import transforms


def is_flag_enabled(val: Any) -> bool:
    """Parse boolean or 'on'/'off' string ablation flags."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if val is None:
        return False
    s = str(val).strip().lower()
    if s in ("on", "true", "1", "yes"):
        return True
    if s in ("off", "false", "0", "no", "", "none"):
        return False
    raise ValueError(f"Invalid ablation flag value: {val!r} (expected 'on'/'off' or bool)")


def get_aug_flags(cfg: Optional[DictConfig]) -> tuple[bool, bool]:
    """Return (colour_on, robust_on) boolean flags from cfg.train.aug."""
    if cfg is None or not hasattr(cfg, "get"):
        return False, False
    train_cfg = cfg.get("train", None)
    if train_cfg is None or not hasattr(train_cfg, "get"):
        return False, False
    aug_cfg = train_cfg.get("aug", None)
    if aug_cfg is None or not hasattr(aug_cfg, "get"):
        return False, False
    colour_on = is_flag_enabled(aug_cfg.get("colour", "off"))
    robust_on = is_flag_enabled(aug_cfg.get("robust", "off"))
    return colour_on, robust_on


def _get_rng(rng: Optional[np.random.Generator] = None) -> np.random.Generator:
    """Return supplied Generator or derive one seeded via Python's random module (worker-safe)."""
    if rng is not None:
        return rng
    return np.random.default_rng(random.randint(0, 2**31 - 1))


def apply_colour_cast(
    img_rgb: np.ndarray,
    r_range: tuple[float, float] = (0.80, 1.25),
    g_range: tuple[float, float] = (0.85, 1.15),
    b_range: tuple[float, float] = (0.80, 1.25),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Apply a random per-channel RGB gain shift while keeping background pixels strictly 0.
    """
    g = _get_rng(rng)
    fg_mask = np.any(img_rgb > 0, axis=-1)

    rf = float(g.uniform(*r_range))
    gf = float(g.uniform(*g_range))
    bf = float(g.uniform(*b_range))

    shifted = img_rgb.astype(np.float32)
    shifted[:, :, 0] *= rf
    shifted[:, :, 1] *= gf
    shifted[:, :, 2] *= bf

    out = np.clip(shifted, 0, 255).astype(np.uint8)
    out[~fg_mask] = 0
    return out


def _jpeg_roundtrip(img_rgb: np.ndarray, quality: int) -> np.ndarray:
    """Encode/decode uint8 RGB array through JPEG compression at the given quality."""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is not None:
            return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return np.array(decoded.convert("RGB"))


def apply_robust_augment(
    img_rgb: np.ndarray,
    p_noise: float = 0.3,
    noise_std_range: tuple[float, float] = (0.0, 16.0),
    p_blur: float = 0.3,
    blur_sigma_range: tuple[float, float] = (0.0, 2.0),
    p_jpeg: float = 0.3,
    jpeg_quality_range: tuple[int, int] = (30, 95),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Apply random acquisition/compression robustness augmentations on foreground pixels only:
      - Gaussian noise: std in [0, 16] with p=0.3
      - Gaussian blur: sigma in [0, 2] with p=0.3
      - JPEG compression: quality in [30, 95] with p=0.3

    Background mask pixels (~any(img_rgb > 0)) remain strictly zero [0, 0, 0].
    """
    g = _get_rng(rng)
    fg_mask = np.any(img_rgb > 0, axis=-1)
    out = img_rgb.copy()

    if not np.any(fg_mask):
        return out

    # 1. Random Gaussian noise (foreground only)
    if float(g.random()) < p_noise:
        std = float(g.uniform(*noise_std_range))
        if std > 0.0:
            noise = g.normal(0.0, std, size=out.shape).astype(np.float32)
            noisy = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            noisy[~fg_mask] = 0
            out = noisy

    # 2. Random Gaussian blur (re-masked to preserve zero background)
    if float(g.random()) < p_blur:
        sigma = float(g.uniform(*blur_sigma_range))
        if sigma > 0.05:
            k = max(3, int(2 * np.ceil(3 * sigma) + 1))
            blurred = cv2.GaussianBlur(out, (k, k), sigma)
            blurred[~fg_mask] = 0
            out = blurred

    # 3. Random JPEG compression (re-masked to preserve zero background)
    if float(g.random()) < p_jpeg:
        q = int(g.integers(int(jpeg_quality_range[0]), int(jpeg_quality_range[1]) + 1))
        compressed = _jpeg_roundtrip(out, q)
        compressed[~fg_mask] = 0
        out = compressed

    out[~fg_mask] = 0
    return out


class MaskPreservingColorJitter:
    """ColorJitter wrapper that keeps external zero background pixels strictly 0."""

    def __init__(
        self,
        brightness: float = 0.25,
        contrast: float = 0.25,
        saturation: float = 0.25,
        hue: float = 0.05,
    ) -> None:
        self.jitter = transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
        )

    def __call__(self, img: Image.Image | np.ndarray) -> Image.Image:
        pil_img = img if isinstance(img, Image.Image) else Image.fromarray(img)
        arr_orig = np.array(pil_img)
        fg_mask = np.any(arr_orig > 0, axis=-1)

        jittered = self.jitter(pil_img)
        arr_jit = np.array(jittered)
        arr_jit[~fg_mask] = 0
        return Image.fromarray(arr_jit)


class RandomColourCast:
    """Random per-channel colour cast augmentation preserving zero background pixels."""

    def __init__(
        self,
        p: float = 0.8,
        r_range: tuple[float, float] = (0.80, 1.25),
        g_range: tuple[float, float] = (0.85, 1.15),
        b_range: tuple[float, float] = (0.80, 1.25),
    ) -> None:
        self.p = float(p)
        self.r_range = r_range
        self.g_range = g_range
        self.b_range = b_range

    def __call__(
        self,
        img: Image.Image | np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Image.Image:
        g = _get_rng(rng)
        pil_img = img if isinstance(img, Image.Image) else Image.fromarray(img)
        if float(g.random()) >= self.p:
            return pil_img
        arr = np.array(pil_img)
        out = apply_colour_cast(
            arr,
            r_range=self.r_range,
            g_range=self.g_range,
            b_range=self.b_range,
            rng=g,
        )
        return Image.fromarray(out)


class RandomRobustAugment:
    """
    Training-only robustness augmentation applying random Gaussian noise (std 0-16),
    blur (sigma 0-2), and JPEG quality (30-95), each with p=0.3, preserving zero background.
    """

    def __init__(
        self,
        p_noise: float = 0.3,
        noise_std_range: tuple[float, float] = (0.0, 16.0),
        p_blur: float = 0.3,
        blur_sigma_range: tuple[float, float] = (0.0, 2.0),
        p_jpeg: float = 0.3,
        jpeg_quality_range: tuple[int, int] = (30, 95),
    ) -> None:
        self.p_noise = float(p_noise)
        self.noise_std_range = noise_std_range
        self.p_blur = float(p_blur)
        self.blur_sigma_range = blur_sigma_range
        self.p_jpeg = float(p_jpeg)
        self.jpeg_quality_range = jpeg_quality_range

    def __call__(
        self,
        img: Image.Image | np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Image.Image:
        pil_img = img if isinstance(img, Image.Image) else Image.fromarray(img)
        arr = np.array(pil_img)
        out = apply_robust_augment(
            arr,
            p_noise=self.p_noise,
            noise_std_range=self.noise_std_range,
            p_blur=self.p_blur,
            blur_sigma_range=self.blur_sigma_range,
            p_jpeg=self.p_jpeg,
            jpeg_quality_range=self.jpeg_quality_range,
            rng=rng,
        )
        return Image.fromarray(out)
