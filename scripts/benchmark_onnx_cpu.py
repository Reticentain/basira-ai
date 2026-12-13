"""
scripts/benchmark_onnx_cpu.py
=============================
Benchmark ONNX Runtime CPU latency (median and p95 ms) for the fp32, fp16,
and int8 models from an export folder with 1 thread and 4 threads.

Usage:
    python scripts/benchmark_onnx_cpu.py --run-name b0_referable_augrobust_s42
    python scripts/benchmark_onnx_cpu.py --onnx-dir checkpoints/b0_referable_augrobust_s42/onnx --threads 1 4
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Any, Optional

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from basira.config import load_config


def save_text_atomic(content: str, path: pathlib.Path) -> None:
    """Write text atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark ONNX Runtime CPU latency (median & p95 ms) for fp32, fp16, int8.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="b0_referable_augrobust_s42",
        help="Run name used to locate default onnx directory and report folder.",
    )
    parser.add_argument(
        "--onnx-dir",
        type=str,
        default=None,
        help="Directory containing <run>_fp32.onnx, <run>_fp16.onnx, <run>_int8.onnx.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 4],
        help="Thread counts to benchmark.",
    )
    parser.add_argument("--input-size", type=int, default=256, help="Square input resolution.")
    parser.add_argument("--n-warmup", type=int, default=5, help="Warmup runs per model/thread config.")
    parser.add_argument("--n-runs", type=int, default=50, help="Timed runs per model/thread config.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for dummy input tensor.")
    parser.add_argument(
        "--report-dir",
        type=str,
        default=None,
        help="Optional directory to save onnx_cpu_latency.json and onnx_cpu_latency.md.",
    )
    return parser.parse_args(argv)


def discover_onnx_variants(onnx_dir: pathlib.Path, run_name: str) -> dict[str, Optional[pathlib.Path]]:
    """Locate fp32, fp16, and int8 ONNX files in onnx_dir."""
    variants: dict[str, Optional[pathlib.Path]] = {}
    for v_name in ("fp32", "fp16", "int8"):
        direct = onnx_dir / f"{run_name}_{v_name}.onnx"
        if direct.exists():
            variants[v_name] = direct
            continue
        matches = sorted(onnx_dir.glob(f"*_{v_name}.onnx"))
        variants[v_name] = matches[0] if matches else None
    return variants


def summarize_latencies_ms(times_ms: list[float]) -> dict[str, float]:
    """Compute median, p95, mean, and min latency in milliseconds."""
    arr = np.asarray(times_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("times_ms must be non-empty.")
    return {
        "median_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
        "min_ms": float(np.min(arr)),
    }


def benchmark_model_cpu(
    onnx_path: pathlib.Path,
    num_threads: int,
    input_size: int = 256,
    n_warmup: int = 5,
    n_runs: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark a single ONNX model on ORT CPUExecutionProvider with num_threads."""
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = int(num_threads)
    sess_opts.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name

    rng = np.random.default_rng(seed)
    x = rng.standard_normal((1, 3, input_size, input_size), dtype=np.float32)

    for _ in range(max(0, n_warmup)):
        session.run(None, {input_name: x})

    times_ms: list[float] = []
    for _ in range(max(1, n_runs)):
        t0 = time.perf_counter()
        session.run(None, {input_name: x})
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    stats = summarize_latencies_ms(times_ms)
    return {
        "onnx_path": str(onnx_path),
        "threads": int(num_threads),
        "n_warmup": int(n_warmup),
        "n_runs": int(n_runs),
        **stats,
    }


def format_latency_markdown(run_name: str, input_size: int, results: list[dict[str, Any]]) -> str:
    """Format CPU benchmark results into a clean markdown table."""
    lines = [
        f"# ONNX Runtime CPU Latency Benchmark (`{run_name}`)",
        "",
        f"- **Provider:** `CPUExecutionProvider`",
        f"- **Input shape:** `(1, 3, {input_size}, {input_size})` (`float32`)",
        "",
        "| Variant | Threads | Median (ms) | p95 (ms) | Mean (ms) | Status |",
        "|:---|---:|---:|---:|---:|:---|",
    ]
    for r in results:
        if r.get("status") != "ok":
            lines.append(f"| `{r['variant']}` | `{r['threads']}` | — | — | — | `{r.get('status', 'missing')}` |")
        else:
            lines.append(
                f"| `{r['variant']}` | `{r['threads']}` | `{r['median_ms']:.2f}` | "
                f"`{r['p95_ms']:.2f}` | `{r['mean_ms']:.2f}` | `ok` |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config()

    run_name = args.run_name.strip()
    onnx_dir = (
        pathlib.Path(args.onnx_dir)
        if args.onnx_dir
        else pathlib.Path(cfg.output.checkpoints) / run_name / "onnx"
    )
    report_dir = (
        pathlib.Path(args.report_dir)
        if args.report_dir
        else pathlib.Path(cfg.output.reports) / run_name
    )

    variants = discover_onnx_variants(onnx_dir, run_name)
    results: list[dict[str, Any]] = []

    print("=" * 68)
    print(f"Basira AI — ONNX Runtime CPU Latency Benchmark ({run_name})")
    print(f"ONNX Dir: {onnx_dir} | Threads: {args.threads} | Input: 1x3x{args.input_size}x{args.input_size}")
    print("=" * 68)

    for v_name in ("fp32", "fp16", "int8"):
        v_path = variants.get(v_name)
        for n_thr in args.threads:
            if v_path is None or not v_path.exists():
                rec = {"variant": v_name, "threads": int(n_thr), "status": "missing"}
                results.append(rec)
                print(f"  [{v_name} | threads={n_thr}] missing")
                continue

            res = benchmark_model_cpu(
                onnx_path=v_path,
                num_threads=int(n_thr),
                input_size=int(args.input_size),
                n_warmup=int(args.n_warmup),
                n_runs=int(args.n_runs),
                seed=int(args.seed),
            )
            res["variant"] = v_name
            res["status"] = "ok"
            results.append(res)
            print(
                f"  [{v_name} | threads={n_thr}] "
                f"median={res['median_ms']:.2f} ms | p95={res['p95_ms']:.2f} ms"
            )

    report_dir.mkdir(parents=True, exist_ok=True)
    save_text_atomic(
        json.dumps({"run_name": run_name, "input_size": int(args.input_size), "results": results}, indent=2),
        report_dir / "onnx_cpu_latency.json",
    )
    save_text_atomic(
        format_latency_markdown(run_name, int(args.input_size), results),
        report_dir / "onnx_cpu_latency.md",
    )
    print(f"\nSaved latency report to {report_dir / 'onnx_cpu_latency.md'}")


if __name__ == "__main__":
    main()
