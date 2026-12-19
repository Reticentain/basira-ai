"""
scripts/sync_app_model.py
=========================
Sync the verified model_card.json and recommended ONNX model file from
reports/<run>/ and checkpoints/<run>/onnx/ into app/model/ for offline PWA use.

Fails loudly if calibration (slope, intercept, operating_threshold) or 5%
quality gate thresholds/stats are missing or still placeholder defaults, or if
an INT8 variant with AUC drop > 0.02 is marked recommended.

Usage:
    python scripts/sync_app_model.py --run-name b0_referable_augrobust_s42
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import sys
from typing import Any, Optional

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))


REQUIRED_GATE_STATS = (
    "sharp_mean",
    "sharp_std",
    "contrast_mean",
    "contrast_std",
    "fill_mean",
    "fill_std",
    "bright_median",
    "bright_std",
)


def save_text_atomic(content: str, path: pathlib.Path) -> None:
    """Write text atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def copy_file_atomic(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Copy a binary file atomically into dst."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".tmp_{os.getpid()}_{dst.name}"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def validate_model_card_for_app(
    card: dict[str, Any],
    export_results: Optional[dict[str, Any]] = None,
    max_auc_drop: float = 0.02,
) -> tuple[str, str]:
    """
    Validate calibration, 5% quality gate thresholds/stats, and recommended model.
    Returns (recommended_variant, recommended_file). Fails loudly on any defect.
    """
    cal = card.get("calibration") or {}
    for key in ("slope", "intercept", "operating_threshold"):
        val = cal.get(key)
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise RuntimeError(f"model_card.json missing valid calibration.{key}: {val!r}")

    if (
        abs(float(cal["slope"]) - 1.0) < 1e-12
        and abs(float(cal["intercept"]) - 0.0) < 1e-12
        and abs(float(cal["operating_threshold"]) - 0.2785) < 1e-12
    ):
        raise RuntimeError(
            "model_card.json still contains placeholder calibration defaults (1.0 / 0.0 / 0.2785)."
        )

    qg = card.get("quality_gate") or {}
    for key in ("composite_score_threshold", "noise_sigma_threshold"):
        val = qg.get(key)
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise RuntimeError(f"model_card.json missing valid quality_gate.{key}: {val!r}")

    stats = qg.get("stats") or {}
    missing_stats = [k for k in REQUIRED_GATE_STATS if k not in stats or stats[k] is None]
    if missing_stats:
        raise RuntimeError(
            f"model_card.json missing quality_gate.stats keys: {missing_stats}"
        )

    rc = card.get("retinal_check") or {}
    rc_mode = card.get("retinal_check_mode", "warn")
    if rc_mode not in ("block", "warn", "off"):
        raise RuntimeError(
            f"model_card.json invalid retinal_check_mode={rc_mode!r}; expected 'block', 'warn', or 'off'."
        )
    if not rc.get("is_fitted") or not rc.get("bounds"):
        raise RuntimeError(
            "model_card.json missing fitted retinal_check bounds. "
            "Run scripts/test_non_retinal.py and scripts/export_onnx.py --refresh-card first."
        )
    f_ood = rc.get("feature_ood") or {}
    if not f_ood.get("is_fitted"):
        raise RuntimeError(
            "model_card.json missing fitted retinal_check.feature_ood (Stage-2 Mahalanobis OOD). "
            "Run scripts/test_non_retinal.py and scripts/export_onnx.py --refresh-card first."
        )
    for k in ("mean", "pca_components", "eigenvalues", "threshold"):
        if f_ood.get(k) is None or (isinstance(f_ood.get(k), list) and len(f_ood[k]) == 0):
            raise RuntimeError(f"model_card.json missing retinal_check.feature_ood.{k}")

    f_probe = card.get("feature_probe") or rc.get("feature_probe")
    if f_probe is not None:
        if not f_probe.get("is_fitted"):
            raise RuntimeError(
                "model_card.json has unfitted feature_probe. Run scripts/train_feature_probe.py and scripts/export_onnx.py --refresh-card first."
            )
        for k in ("weights", "bias", "threshold"):
            if f_probe.get(k) is None or (isinstance(f_probe.get(k), list) and len(f_probe[k]) == 0):
                raise RuntimeError(f"model_card.json missing feature_probe.{k}")

    model_sec = card.get("model") or {}
    rec_var = model_sec.get("recommended_variant")
    rec_file = model_sec.get("recommended_file")
    if not rec_var or not rec_file:
        raise RuntimeError(
            f"model_card.json missing model.recommended_variant ({rec_var!r}) or model.recommended_file ({rec_file!r})."
        )

    if str(rec_var).lower().startswith("int8") and export_results is not None:
        v_data = (export_results.get("variants") or {}).get(str(rec_var)) or {}
        val_drop = (v_data.get("eyepacs_val") or {}).get("auc_drop")
        tst_drop = (v_data.get("eyepacs_test_5k") or {}).get("auc_drop")
        if val_drop is None or tst_drop is None or float(val_drop) > max_auc_drop or float(tst_drop) > max_auc_drop:
            raise RuntimeError(
                f"Refusing to sync INT8 variant '{rec_var}' with AUC drop > {max_auc_drop:.2f} "
                f"(val_drop={val_drop}, test_drop={tst_drop})."
            )

    return str(rec_var), str(rec_file)


def resolve_recommended_onnx_source(
    card: dict[str, Any],
    rec_var: str,
    rec_file: str,
    onnx_dir: Optional[pathlib.Path] = None,
) -> pathlib.Path:
    """Locate the recommended ONNX artifact on disk, failing loudly if absent."""
    candidates: list[pathlib.Path] = []
    artifacts = (card.get("model") or {}).get("artifacts") or {}
    art_path = (artifacts.get(rec_var) or {}).get("path")
    if art_path:
        candidates.append(pathlib.Path(art_path))
    if onnx_dir is not None:
        candidates.append(onnx_dir / rec_file)
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Recommended ONNX file '{rec_file}' (variant='{rec_var}') not found in candidates: "
        + ", ".join(str(c) for c in candidates)
    )


def sync_app_model(
    report_dir: pathlib.Path,
    onnx_dir: Optional[pathlib.Path],
    app_model_dir: pathlib.Path,
) -> dict[str, Any]:
    """Validate and copy model_card.json + recommended ONNX file into app/model/."""
    src_card_path = report_dir / "model_card.json"
    if not src_card_path.is_file():
        raise FileNotFoundError(f"Source model_card.json not found: {src_card_path}")

    with open(src_card_path, "r", encoding="utf-8") as f:
        card = json.load(f)

    export_res: Optional[dict[str, Any]] = None
    export_res_path = report_dir / "export_results.json"
    if export_res_path.is_file():
        with open(export_res_path, "r", encoding="utf-8") as f:
            export_res = json.load(f)

    rec_var, rec_file = validate_model_card_for_app(card, export_results=export_res)
    src_onnx = resolve_recommended_onnx_source(card, rec_var, rec_file, onnx_dir=onnx_dir)

    dst_onnx = app_model_dir / rec_file
    src_bytes = src_onnx.stat().st_size
    if src_bytes <= 1024 * 1024:
        raise RuntimeError(
            f"Refusing to sync ONNX file smaller than 1 MB ({src_onnx}: {src_bytes} bytes)."
        )
    copy_file_atomic(src_onnx, dst_onnx)
    dst_bytes = dst_onnx.stat().st_size
    if dst_bytes != src_bytes or dst_bytes <= 1024 * 1024:
        raise RuntimeError(
            f"Copied ONNX verification failed ({dst_onnx}: dst={dst_bytes} bytes, src={src_bytes} bytes)."
        )

    card["model"]["recommended_variant"] = rec_var
    card["model"]["recommended_file"] = rec_file
    card["model"]["app_model_path"] = f"model/{rec_file}"

    dst_card_path = app_model_dir / "model_card.json"
    save_text_atomic(json.dumps(card, indent=2) + "\n", dst_card_path)

    return {
        "src_card": str(src_card_path),
        "dst_card": str(dst_card_path),
        "src_onnx": str(src_onnx),
        "dst_onnx": str(dst_onnx),
        "recommended_variant": rec_var,
        "recommended_file": rec_file,
        "onnx_size_mb": float(dst_onnx.stat().st_size / (1024.0 * 1024.0)),
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy verified model_card.json and recommended ONNX artifact into app/model/.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-name", type=str, default="b0_referable_augrobust_s42", help="Run name.")
    parser.add_argument("--report-dir", type=str, default=None, help="Reports directory override.")
    parser.add_argument("--onnx-dir", type=str, default=None, help="ONNX export directory override.")
    parser.add_argument(
        "--app-model-dir",
        type=str,
        default=str(_REPO_ROOT / "app" / "model"),
        help="Destination app/model directory.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    run_name = args.run_name.strip()

    if args.report_dir is None or args.onnx_dir is None:
        from basira.config import load_config

        cfg = load_config()
        report_dir = pathlib.Path(args.report_dir) if args.report_dir else pathlib.Path(cfg.output.reports) / run_name
        onnx_dir = pathlib.Path(args.onnx_dir) if args.onnx_dir else pathlib.Path(cfg.output.checkpoints) / run_name / "onnx"
    else:
        report_dir = pathlib.Path(args.report_dir)
        onnx_dir = pathlib.Path(args.onnx_dir)

    res = sync_app_model(
        report_dir=report_dir,
        onnx_dir=onnx_dir,
        app_model_dir=pathlib.Path(args.app_model_dir),
    )
    print(f"✓ Synced ONNX       : {res['dst_onnx']} ({res['onnx_size_mb']:.2f} MB)")
    print(f"✓ Synced model card : {res['dst_card']} (variant={res['recommended_variant']})")


if __name__ == "__main__":
    main()
