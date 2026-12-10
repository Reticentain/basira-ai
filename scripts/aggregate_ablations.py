"""
scripts/aggregate_ablations.py
==============================
Aggregate ablation run evaluations into ONE consolidated comparison table.

Reads `reports/<run>/results.json` for each ablation run and builds a single
comparison table reporting:
  - Validation selection metrics on `eyepacs_val` ONLY:
      * Val AUC
      * Val Sens@90Spec
  - Frozen-threshold test metrics for every evaluation dataset
    (e.g. eyepacs_test, aptos_deduped, messidor2_test, idrid_test):
      * AUC
      * Sensitivity at frozen val threshold
      * Specificity at frozen val threshold

Outputs (saved atomically to <output-dir>, default <reports-root>/ablations/):
  - ablations_table.md
  - ablations_results.json
  - ablations_table.csv

Usage:
    python scripts/aggregate_ablations.py --runs run_baseline run_384 run_noclahe
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import pathlib
import sys
import time
from typing import Any, Optional

import numpy as np

# Repository path bootstrap
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import apply_overrides, load_config
from basira.models.backbone import (
    count_parameters,
    estimate_onnx_size_bytes,
    estimate_onnx_size_mb,
    resolve_timm_backbone_name,
)

CANONICAL_TEST_DATASETS = [
    "eyepacs_test",
    "aptos_deduped",
    "messidor2_test",
    "idrid_test",
]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build one ablation comparison table from reports/<run>/results.json.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Ablation run names to compare. If omitted, auto-discovers runs with results.json.",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Optional display labels aligned 1-to-1 with --runs.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Test datasets to include in the table (default: all non-val datasets in results.json).",
    )
    parser.add_argument(
        "--reports-root",
        type=str,
        default=None,
        help="Root directory containing run report folders (default: cfg.output.reports).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for ablation table files (default: <reports-root>/ablations).",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Optional baseline run name for delta computation in JSON output.",
    )
    parser.add_argument(
        "--set",
        nargs="*",
        dest="set_overrides",
        default=[],
        metavar="KEY=VALUE",
        help="Config overrides as key=value pairs.",
    )
    return parser.parse_args(argv)


def locate_run_results(run_name: str, reports_root: pathlib.Path) -> pathlib.Path:
    """Locate results.json for a given run name."""
    candidates = [
        reports_root / run_name / "results.json",
        reports_root / "reports" / run_name / "results.json",
        _REPO_ROOT / "reports" / run_name / "results.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not find 'results.json' for run '{run_name}'. Checked:\n"
        + "\n".join(f"  - {c}" for c in candidates)
    )


def load_run_results(run_name: str, reports_root: pathlib.Path) -> dict[str, Any]:
    """Load parsed results.json for a given run."""
    path = locate_run_results(run_name, reports_root)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def discover_runs(reports_root: pathlib.Path) -> list[str]:
    """Auto-discover run directories under reports_root that contain results.json."""
    if not reports_root.is_dir():
        return []
    found: list[str] = []
    for p in sorted(reports_root.iterdir()):
        if p.is_dir() and not p.name.startswith(".") and (p / "results.json").exists():
            found.append(p.name)
    return found


def extract_metric_value(metric_obj: Any) -> float:
    """Extract float value from scalar or {'val': ...} metric dict."""
    if metric_obj is None:
        return float("nan")
    if isinstance(metric_obj, dict):
        if "val" in metric_obj:
            return float(metric_obj["val"])
        if "value" in metric_obj:
            return float(metric_obj["value"])
        return float("nan")
    return float(metric_obj)


def extract_val_metrics(res: dict[str, Any]) -> tuple[float, float]:
    """
    Extract (eyepacs_val AUC, eyepacs_val Sens@90Spec) from results.json payload.
    """
    datasets = res.get("datasets", {})
    val_entry = datasets.get("eyepacs_val", {}) if isinstance(datasets, dict) else {}
    cal_val = res.get("calibration", {}).get("validation_metrics", {})

    val_auc = extract_metric_value(val_entry.get("auc"))
    if np.isnan(val_auc):
        val_auc = extract_metric_value(cal_val.get("auc"))

    val_sens = extract_metric_value(val_entry.get("sensitivity"))
    if np.isnan(val_sens):
        oracle_obj = val_entry.get("oracle (tuned on this set, not deployable)", {})
        if isinstance(oracle_obj, dict):
            val_sens = extract_metric_value(oracle_obj.get("sensitivity"))
    if np.isnan(val_sens):
        val_sens = extract_metric_value(cal_val.get("sensitivity"))

    return val_auc, val_sens


_PARAM_COUNT_CACHE: dict[str, Optional[int]] = {}


def _infer_param_count_from_backbone(backbone: Optional[str]) -> Optional[int]:
    """Compute parameter count for a timm backbone lazily (cached per backbone name)."""
    if not backbone or backbone == "unknown":
        return None
    timm_name = resolve_timm_backbone_name(backbone)
    if timm_name in _PARAM_COUNT_CACHE:
        return _PARAM_COUNT_CACHE[timm_name]
    try:
        import timm
        m = timm.create_model(timm_name, pretrained=False, num_classes=1)
        n_p = count_parameters(m)
    except Exception:
        n_p = None
    _PARAM_COUNT_CACHE[timm_name] = n_p
    return n_p


def extract_model_metadata(res: dict[str, Any]) -> dict[str, Any]:
    """
    Extract backbone, input size, distillation settings, parameter count,
    and ONNX-estimated size (params * bytes) from a run's results.json payload.
    """
    ablation = res.get("ablation", {}) if isinstance(res.get("ablation"), dict) else {}
    cfg_blob = res.get("config", {}) if isinstance(res.get("config"), dict) else {}

    raw_backbone = (
        res.get("backbone")
        or res.get("model")
        or ablation.get("backbone")
        or cfg_blob.get("model", {}).get("backbone")
    )
    backbone = resolve_timm_backbone_name(raw_backbone) if raw_backbone else "unknown"

    raw_size = (
        res.get("input_size")
        or ablation.get("image_size")
        or cfg_blob.get("image", {}).get("size")
    )
    input_size = int(raw_size) if raw_size is not None else None

    distill_raw = (
        res.get("distill")
        or ablation.get("distill")
        or cfg_blob.get("train", {}).get("distill")
    )
    if isinstance(distill_raw, dict):
        logits_val = distill_raw.get("logits")
        enabled = bool(
            distill_raw.get("enabled")
            or (logits_val is not None and str(logits_val).strip() not in ("", "none", "null"))
        )
        alpha_val = distill_raw.get("alpha", 0.5)
        t_val = distill_raw.get("T", 2.0)
        distill_summary = f"on (a={alpha_val}, T={t_val})" if enabled else "off"
        distill_info = {
            "enabled": enabled,
            "alpha": float(alpha_val) if enabled else None,
            "T": float(t_val) if enabled else None,
            "summary": distill_summary,
        }
    else:
        distill_info = {"enabled": False, "alpha": None, "T": None, "summary": "off"}

    raw_params = res.get("parameter_count") or res.get("num_parameters")
    if raw_params is not None:
        param_count: Optional[int] = int(raw_params)
    else:
        param_count = _infer_param_count_from_backbone(backbone)

    raw_est_bytes = res.get("estimated_onnx_size_bytes")
    raw_est_mb = res.get("estimated_onnx_size_mb")
    if raw_est_bytes is not None:
        est_bytes: Optional[int] = int(raw_est_bytes)
        est_mb: Optional[float] = float(raw_est_mb) if raw_est_mb is not None else float(est_bytes / (1024.0 * 1024.0))
    elif raw_est_mb is not None:
        est_mb = float(raw_est_mb)
        est_bytes = int(round(est_mb * 1024.0 * 1024.0))
    elif param_count is not None:
        est_bytes = estimate_onnx_size_bytes(param_count, bytes_per_param=4)
        est_mb = estimate_onnx_size_mb(param_count, bytes_per_param=4)
    else:
        est_bytes = None
        est_mb = None

    return {
        "backbone": backbone,
        "input_size": input_size,
        "distill": distill_info,
        "distill_summary": distill_info["summary"],
        "parameter_count": param_count,
        "estimated_onnx_size_bytes": est_bytes,
        "estimated_onnx_size_mb": est_mb,
    }


def aggregate_ablations_data(
    runs: list[str],
    runs_results: list[dict[str, Any]],
    labels: Optional[list[str]] = None,
    datasets: Optional[list[str]] = None,
    baseline: Optional[str] = None,
) -> dict[str, Any]:
    """
    Build a structured ablation comparison summary across all runs and datasets.
    """
    if len(runs) != len(runs_results):
        raise ValueError("Length mismatch between runs and runs_results.")
    if labels is not None and len(labels) != len(runs):
        raise ValueError("Length mismatch between --labels and --runs.")

    display_labels = labels if labels is not None else list(runs)

    # Determine test datasets to include (exclude eyepacs_val which has dedicated Val columns)
    if datasets is not None:
        target_datasets = [d for d in datasets if d != "eyepacs_val"]
    else:
        discovered: list[str] = []
        for res in runs_results:
            for dname in res.get("datasets", {}):
                if dname != "eyepacs_val" and dname not in discovered:
                    discovered.append(dname)
        target_datasets = [d for d in CANONICAL_TEST_DATASETS if d in discovered]
        target_datasets += [d for d in discovered if d not in target_datasets]

    rows: list[dict[str, Any]] = []
    for run_name, label, res in zip(runs, display_labels, runs_results):
        val_auc, val_sens = extract_val_metrics(res)
        thresh_raw = res.get(
            "operating_threshold",
            res.get("calibration", {}).get("operating_threshold", float("nan")),
        )
        operating_threshold = float(thresh_raw) if thresh_raw is not None else float("nan")
        model_meta = extract_model_metadata(res)

        dsets_blob = res.get("datasets", {})
        test_metrics: dict[str, dict[str, float]] = {}
        for dname in target_datasets:
            d_dict = dsets_blob.get(dname, {})
            test_metrics[dname] = {
                "auc": extract_metric_value(d_dict.get("auc")),
                "sensitivity": extract_metric_value(d_dict.get("sensitivity")),
                "specificity": extract_metric_value(d_dict.get("specificity")),
            }

        rows.append({
            "run_name": run_name,
            "label": label,
            "backbone": model_meta["backbone"],
            "input_size": model_meta["input_size"],
            "distill": model_meta["distill"],
            "distill_summary": model_meta["distill_summary"],
            "parameter_count": model_meta["parameter_count"],
            "estimated_onnx_size_bytes": model_meta["estimated_onnx_size_bytes"],
            "estimated_onnx_size_mb": model_meta["estimated_onnx_size_mb"],
            "operating_threshold": operating_threshold,
            "val_selection_dataset": "eyepacs_val",
            "val_auc": val_auc,
            "val_sens_at_90spec": val_sens,
            "datasets": test_metrics,
        })

    baseline_row = None
    if baseline:
        for row in rows:
            if row["run_name"] == baseline:
                baseline_row = row
                break
    elif rows:
        baseline_row = rows[0]

    if baseline_row is not None:
        for row in rows:
            deltas: dict[str, Any] = {
                "val_auc_delta": float(row["val_auc"] - baseline_row["val_auc"]),
                "val_sens_at_90spec_delta": float(
                    row["val_sens_at_90spec"] - baseline_row["val_sens_at_90spec"]
                ),
                "datasets": {},
            }
            for dname in target_datasets:
                m_cur = row["datasets"][dname]
                m_base = baseline_row["datasets"][dname]
                deltas["datasets"][dname] = {
                    "auc_delta": float(m_cur["auc"] - m_base["auc"]),
                    "sensitivity_delta": float(m_cur["sensitivity"] - m_base["sensitivity"]),
                    "specificity_delta": float(m_cur["specificity"] - m_base["specificity"]),
                }
            row["deltas_vs_baseline"] = deltas

    return {
        "runs": list(runs),
        "baseline_run": baseline_row["run_name"] if baseline_row else None,
        "test_datasets": target_datasets,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": rows,
    }


def _fmt_float(val: float) -> str:
    if val is None or np.isnan(val):
        return "N/A"
    return f"{val:.4f}"


def generate_ablations_markdown(agg_data: dict[str, Any]) -> str:
    """
    Build ONE consolidated Markdown table comparing all ablation runs across
    eyepacs_val and every test dataset at the frozen validation threshold.
    """
    target_datasets = agg_data.get("test_datasets", [])
    rows = agg_data.get("rows", [])

    headers = [
        "Run",
        "Backbone",
        "Input Size",
        "Distill",
        "Params",
        "Est. ONNX Size (MB)",
        "Frozen Thresh",
        "eyepacs_val AUC",
        "eyepacs_val Sens@90Spec",
    ]
    alignments = [":---", ":---", ":---:", ":---", "---:", "---:", ":---:", ":---:", ":---:"]
    for dname in target_datasets:
        headers.extend([f"{dname} AUC", f"{dname} Sens", f"{dname} Spec"])
        alignments.extend([":---:", ":---:", ":---:"])

    lines = [
        "# Basira AI — Ablation Comparison Summary",
        "",
        f"**Runs Compared:** {len(rows)}  |  **Model & Threshold Selection:** `eyepacs_val` only",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(alignments) + "|",
    ]

    for row in rows:
        in_sz = f"{row['input_size']}x{row['input_size']}" if row.get("input_size") else "N/A"
        params_str = f"{row['parameter_count']:,}" if row.get("parameter_count") is not None else "N/A"
        onnx_mb_str = f"{row['estimated_onnx_size_mb']:.2f}" if row.get("estimated_onnx_size_mb") is not None else "N/A"
        cells = [
            f"`{row['label']}`",
            f"`{row.get('backbone', 'unknown')}`",
            in_sz,
            row.get("distill_summary", "off"),
            params_str,
            onnx_mb_str,
            _fmt_float(row["operating_threshold"]),
            _fmt_float(row["val_auc"]),
            _fmt_float(row["val_sens_at_90spec"]),
        ]
        for dname in target_datasets:
            m = row["datasets"].get(dname, {})
            cells.extend([
                _fmt_float(m.get("auc", float("nan"))),
                _fmt_float(m.get("sensitivity", float("nan"))),
                _fmt_float(m.get("specificity", float("nan"))),
            ])
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "### Notes",
        "- All models and operating thresholds were selected exclusively on `eyepacs_val`.",
        "- Test-set `Sens` and `Spec` are reported at the frozen `eyepacs_val` operating threshold without test-set retuning.",
        "- `Est. ONNX Size (MB)` estimates fp32 model parameter storage (`parameter_count * 4` bytes / 1024^2).",
    ])
    return "\n".join(lines) + "\n"


def generate_ablations_csv(agg_data: dict[str, Any]) -> str:
    """Serialize the single ablation comparison table as CSV."""
    target_datasets = agg_data.get("test_datasets", [])
    rows = agg_data.get("rows", [])

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")

    header = [
        "run_name",
        "label",
        "backbone",
        "input_size",
        "distill",
        "parameter_count",
        "estimated_onnx_size_bytes",
        "estimated_onnx_size_mb",
        "operating_threshold",
        "eyepacs_val_auc",
        "eyepacs_val_sens_at_90spec",
    ]
    for dname in target_datasets:
        header.extend([f"{dname}_auc", f"{dname}_sensitivity", f"{dname}_specificity"])
    writer.writerow(header)

    for row in rows:
        out_row: list[Any] = [
            row["run_name"],
            row["label"],
            row.get("backbone", "unknown"),
            row.get("input_size", ""),
            row.get("distill_summary", "off"),
            row.get("parameter_count", ""),
            row.get("estimated_onnx_size_bytes", ""),
            row.get("estimated_onnx_size_mb", ""),
            row["operating_threshold"],
            row["val_auc"],
            row["val_sens_at_90spec"],
        ]
        for dname in target_datasets:
            m = row["datasets"].get(dname, {})
            out_row.extend([
                m.get("auc", float("nan")),
                m.get("sensitivity", float("nan")),
                m.get("specificity", float("nan")),
            ])
        writer.writerow(out_row)

    return buf.getvalue()


def save_atomic(content: str, filepath: pathlib.Path) -> None:
    """Atomically write text content to file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp = filepath.parent / f".tmp_{os.getpid()}_{filepath.name}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, filepath)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.set_overrides:
        apply_overrides(cfg, args.set_overrides)

    reports_root = (
        pathlib.Path(args.reports_root)
        if args.reports_root
        else pathlib.Path(cfg.output.reports)
    )
    output_dir = (
        pathlib.Path(args.output_dir)
        if args.output_dir
        else reports_root / "ablations"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = args.runs if args.runs else discover_runs(reports_root)
    if not runs:
        raise FileNotFoundError(
            f"No ablation runs with results.json found under '{reports_root}'. "
            "Pass --runs explicitly or check --reports-root."
        )

    print("=" * 75)
    print(f"Basira AI — Ablation Aggregation ({len(runs)} runs)")
    print(f"Reports Root : {reports_root}")
    print(f"Output Dir   : {output_dir}")
    print("=" * 75)

    runs_results = [load_run_results(r.strip(), reports_root) for r in runs]
    agg_data = aggregate_ablations_data(
        runs=[r.strip() for r in runs],
        runs_results=runs_results,
        labels=args.labels,
        datasets=args.datasets,
        baseline=args.baseline,
    )

    json_path = output_dir / "ablations_results.json"
    save_atomic(json.dumps(agg_data, indent=2), json_path)
    print(f"  ✓ Saved ablations JSON  : {json_path}")

    md_content = generate_ablations_markdown(agg_data)
    md_path = output_dir / "ablations_table.md"
    save_atomic(md_content, md_path)
    print(f"  ✓ Saved ablations table : {md_path}")

    csv_content = generate_ablations_csv(agg_data)
    csv_path = output_dir / "ablations_table.csv"
    save_atomic(csv_content, csv_path)
    print(f"  ✓ Saved ablations CSV   : {csv_path}")

    print("\n" + md_content)


if __name__ == "__main__":
    main()
