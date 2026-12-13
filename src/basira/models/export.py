"""
src/basira/models/export.py
===========================
ONNX export utilities with generic last spatial feature-layer selection.
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import pathlib
from typing import Any, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn

from basira.models.backbone import (
    count_parameters,
    estimate_onnx_size_bytes,
    estimate_onnx_size_mb,
    find_last_feature_layer,
)


class _ModelWithFeatureOutput(nn.Module):
    """Wraps a classifier so forward() returns (logits, last_feature_map)."""

    def __init__(self, model: nn.Module, feature_layer: nn.Module) -> None:
        super().__init__()
        self.model = model
        self._feature_layer = feature_layer
        self._captured: Optional[torch.Tensor] = None
        self._hook = self._feature_layer.register_forward_hook(self._save_feature)

    def _save_feature(self, _mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        self._captured = out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._captured = None
        logits = self.model(x)
        if self._captured is None:
            raise RuntimeError("Feature hook failed to capture last feature layer output.")
        return logits, self._captured

    def remove_hook(self) -> None:
        self._hook.remove()


def export_model_to_onnx(
    model: nn.Module,
    output_path: str | pathlib.Path,
    input_size: tuple[int, int] = (256, 256),
    opset_version: int = 17,
    include_features: bool = False,
    logit_output_name: str = "logits",
    feature_output_name: str = "last_features",
) -> dict[str, Any]:
    """
    Export a trained PyTorch model to ONNX atomically while resolving the
    last pre-pooling spatial feature layer generically.
    """
    out_p = pathlib.Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    was_training = model.training
    cpu_model = model.to("cpu", memory_format=torch.contiguous_format)
    cpu_model.eval()

    feat_mod, feat_name, feat_shape = find_last_feature_layer(cpu_model, input_size=input_size)
    n_params = count_parameters(cpu_model)
    est_bytes = estimate_onnx_size_bytes(n_params)
    est_mb = estimate_onnx_size_mb(n_params)

    dummy = torch.randn(1, 3, int(input_size[0]), int(input_size[1]), dtype=torch.float32)
    tmp_path = out_p.parent / f".tmp_{os.getpid()}_{out_p.name}"

    wrapper: Optional[_ModelWithFeatureOutput] = None
    export_mod: nn.Module = cpu_model
    output_names = [logit_output_name]
    dynamic_axes: dict[str, dict[int, str]] = {
        "input": {0: "batch_size"},
        logit_output_name: {0: "batch_size"},
    }

    if include_features:
        wrapper = _ModelWithFeatureOutput(cpu_model, feat_mod)
        export_mod = wrapper
        output_names = [logit_output_name, feature_output_name]
        dynamic_axes[feature_output_name] = {0: "batch_size"}

    try:
        export_kwargs: dict[str, Any] = {
            "export_params": True,
            "opset_version": int(opset_version),
            "do_constant_folding": True,
            "input_names": ["input"],
            "output_names": output_names,
            "dynamic_axes": dynamic_axes,
        }
        # Force legacy TorchScript ONNX exporter on PyTorch 2.6+ so forward hooks
        # in _ModelWithFeatureOutput and dynamic_axes work cleanly with opset 17.
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False

        torch.onnx.export(export_mod, dummy, str(tmp_path), **export_kwargs)
        os.replace(tmp_path, out_p)
    finally:
        if wrapper is not None:
            wrapper.remove_hook()
        if was_training:
            cpu_model.train()

    actual_bytes = int(out_p.stat().st_size) if out_p.exists() else 0
    return {
        "onnx_path": str(out_p),
        "last_feature_layer": feat_name,
        "feature_shape": list(feat_shape),
        "input_size": [int(input_size[0]), int(input_size[1])],
        "output_names": output_names,
        "opset_version": int(opset_version),
        "parameter_count": n_params,
        "estimated_onnx_size_bytes": est_bytes,
        "estimated_onnx_size_mb": est_mb,
        "actual_onnx_size_bytes": actual_bytes,
        "actual_onnx_size_mb": float(actual_bytes / (1024.0 * 1024.0)),
    }


def _store_initializers_as_fp16(fp32_path: pathlib.Path, out_tmp_path: pathlib.Path) -> None:
    """
    Convert large float32 ONNX weight initializers to float16 and insert Cast(->FLOAT)
    nodes before consumers. Keeps 100% compatibility with ONNXRuntime CPU kernels
    while achieving ~50% weight size compression and IEEE-754 float16 weight precision.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(fp32_path))
    graph = model.graph

    cast_nodes = []
    converted_names: set[str] = set()
    new_inits = []

    for init in list(graph.initializer):
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= 16:
                arr_f16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                fp16_name = f"{init.name}__fp16"
                new_inits.append(numpy_helper.from_array(arr_f16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                    )
                )
                converted_names.add(init.name)
                continue
        new_inits.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    # Remove stale graph.input entries matching converted initializers (legacy IR compat)
    kept_inputs = [inp for inp in graph.input if inp.name not in converted_names]
    del graph.input[:]
    graph.input.extend(kept_inputs)

    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes + existing_nodes)

    onnx.checker.check_model(model)
    onnx.save(model, str(out_tmp_path))


def convert_onnx_fp32_to_fp16(
    fp32_path: str | pathlib.Path,
    fp16_path: str | pathlib.Path,
    input_size: tuple[int, int] = (256, 256),
) -> dict[str, Any]:
    """
    Convert an FP32 ONNX model to FP16 atomically and verify it runs on ONNXRuntime CPU.

    Attempts native FP16 graph conversion via `onnxconverter_common` when installed
    (checking CPU execution), and falls back to storing FP16 weight initializers with
    runtime Cast-to-FP32 if `onnxconverter_common` is unavailable or CPU lacks an FP16 kernel.
    """
    import onnxruntime as ort

    src_p = pathlib.Path(fp32_path)
    dst_p = pathlib.Path(fp16_path)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_p.parent / f".tmp_{os.getpid()}_{dst_p.name}"

    mode_used = "fp16_weights_cpu_safe"
    dummy = np.zeros((1, 3, int(input_size[0]), int(input_size[1])), dtype=np.float32)

    try:
        converted_native = False
        if importlib.util.find_spec("onnxconverter_common") is not None:
            import onnx
            from onnxconverter_common import float16

            try:
                m_f32 = onnx.load(str(src_p))
                m_f16 = float16.convert_float_to_float16(m_f32, keep_io_types=True)
                onnx.save(m_f16, str(tmp_p))
                sess = ort.InferenceSession(str(tmp_p), providers=["CPUExecutionProvider"])
                in_name = sess.get_inputs()[0].name
                sess.run(None, {in_name: dummy})
                converted_native = True
                mode_used = "native_fp16"
            except Exception:
                converted_native = False

        if not converted_native:
            _store_initializers_as_fp16(src_p, tmp_p)
            sess = ort.InferenceSession(str(tmp_p), providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            sess.run(None, {in_name: dummy})
            mode_used = "fp16_weights_cpu_safe"

        os.replace(tmp_p, dst_p)
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass

    actual_bytes = int(dst_p.stat().st_size) if dst_p.exists() else 0
    return {
        "onnx_path": str(dst_p),
        "fp16_mode": mode_used,
        "actual_onnx_size_bytes": actual_bytes,
        "actual_onnx_size_mb": float(actual_bytes / (1024.0 * 1024.0)),
    }


class _ArrayCalibrationReader:
    """ONNXRuntime CalibrationDataReader iterating over numpy image batches."""

    def __init__(self, input_name: str, samples: Iterable[np.ndarray]) -> None:
        self.input_name = input_name
        self._samples = list(samples)
        self._idx = 0

    def get_next(self) -> Optional[dict[str, np.ndarray]]:
        if self._idx >= len(self._samples):
            return None
        arr = np.asarray(self._samples[self._idx], dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        self._idx += 1
        return {self.input_name: arr}

    def rewind(self) -> None:
        self._idx = 0


def identify_sensitive_nodes_for_int8(onnx_path: str | pathlib.Path) -> list[str]:
    """
    Identify sensitive ONNX nodes to exclude from INT8 quantization:
      1. First stem Conv node
      2. Squeeze-and-Excite (SE) path: GlobalAveragePool, SE Convs, Sigmoid/HardSigmoid, Mul
      3. Classifier / head nodes (Gemm, MatMul, or final Conv feeding logit)
    Works via graph topology and node-name heuristics.
    """
    import onnx

    model = onnx.load(str(onnx_path))
    graph = model.graph
    nodes = list(graph.node)

    # Map tensor name -> producer node index and consumer node indices
    producer_of: dict[str, int] = {}
    consumers_of: dict[str, list[int]] = {}
    for idx, node in enumerate(nodes):
        for out_name in node.output:
            if out_name:
                producer_of[out_name] = idx
        for inp_name in node.input:
            if inp_name:
                consumers_of.setdefault(inp_name, []).append(idx)

    excluded_indices: set[int] = set()

    # 1. First stem Conv
    for idx, node in enumerate(nodes):
        if node.op_type == "Conv":
            excluded_indices.add(idx)
            break

    # 2. Classifier / head (all Gemm / MatMul, plus any node directly producing graph outputs)
    output_names = {o.name for o in graph.output}
    for idx, node in enumerate(nodes):
        if node.op_type in ("Gemm", "MatMul"):
            excluded_indices.add(idx)
        if any(o in output_names for o in node.output):
            excluded_indices.add(idx)

    # 3. Squeeze-and-Excite (SE) path: GlobalAveragePool -> SE Convs -> Sigmoid/HardSigmoid -> Mul
    for idx, node in enumerate(nodes):
        if node.op_type in ("GlobalAveragePool", "Sigmoid", "HardSigmoid"):
            excluded_indices.add(idx)

        if node.op_type == "GlobalAveragePool":
            # BFS up to 6 hops forward along SE branch until Sigmoid/HardSigmoid and its Mul consumer
            queue: list[tuple[int, int]] = [(idx, 0)]
            visited: set[int] = {idx}
            branch_nodes: list[int] = []
            found_sigmoid = False
            while queue:
                cur_idx, depth = queue.pop(0)
                if depth >= 6:
                    continue
                for out_name in nodes[cur_idx].output:
                    for nxt_idx in consumers_of.get(out_name, []):
                        if nxt_idx in visited:
                            continue
                        visited.add(nxt_idx)
                        nxt_op = nodes[nxt_idx].op_type
                        branch_nodes.append(nxt_idx)
                        if nxt_op in ("Sigmoid", "HardSigmoid"):
                            found_sigmoid = True
                            # Also exclude immediate Mul consumers of Sigmoid
                            for sig_out in nodes[nxt_idx].output:
                                for mul_idx in consumers_of.get(sig_out, []):
                                    if nodes[mul_idx].op_type == "Mul":
                                        excluded_indices.add(mul_idx)
                        elif nxt_op in ("Conv", "Relu", "Clip", "HardSwish", "SiLU", "Swish", "Reshape", "Flatten", "Unsqueeze", "Squeeze"):
                            queue.append((nxt_idx, depth + 1))
            if found_sigmoid:
                excluded_indices.update(branch_nodes)

        # Also catch any Mul directly consuming a Sigmoid/HardSigmoid
        if node.op_type == "Mul":
            for inp_name in node.input:
                p_idx = producer_of.get(inp_name)
                if p_idx is not None and nodes[p_idx].op_type in ("Sigmoid", "HardSigmoid"):
                    excluded_indices.add(idx)

        # Name-based fallback if TorchScript preserved module names
        lname = (node.name or "").lower()
        if any(tok in lname for tok in ("conv_stem", "classifier", "head", ".fc", "se.", "squeeze_excite")):
            excluded_indices.add(idx)

    excluded_names: list[str] = []
    for idx in sorted(excluded_indices):
        n_name = nodes[idx].name
        if n_name:
            excluded_names.append(n_name)
    return excluded_names


def quantize_onnx_static_qdq(
    fp32_path: str | pathlib.Path,
    int8_path: str | pathlib.Path,
    calibration_samples: Iterable[np.ndarray],
    input_name: str = "input",
    per_channel: bool = True,
    calibrate_method: str = "MinMax",
    percentile: float = 99.99,
    quant_format: str = "QDQ",
    nodes_to_exclude: Optional[list[str]] = None,
    activation_symmetric: bool = False,
    weight_symmetric: bool = True,
) -> dict[str, Any]:
    """
    Perform static INT8 (QDQ or QOperator) quantization calibrated on `calibration_samples`
    and save atomically. Verified runnable on ONNXRuntime CPUExecutionProvider.
    """
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    src_p = pathlib.Path(fp32_path)
    dst_p = pathlib.Path(int8_path)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_pre = dst_p.parent / f".tmp_{os.getpid()}_pre_{src_p.name}"
    tmp_out = dst_p.parent / f".tmp_{os.getpid()}_{dst_p.name}"

    samples_list = [np.asarray(s, dtype=np.float32) for s in calibration_samples]
    if not samples_list:
        raise ValueError("calibration_samples must contain at least one image tensor for static INT8 quantization.")

    method_key = calibrate_method.strip().lower()
    if method_key == "percentile":
        calib_enum = CalibrationMethod.Percentile
    elif method_key == "entropy":
        calib_enum = CalibrationMethod.Entropy
    else:
        calib_enum = CalibrationMethod.MinMax

    fmt_key = quant_format.strip().lower()
    fmt_enum = QuantFormat.QOperator if fmt_key == "qoperator" else QuantFormat.QDQ

    model_for_quant = src_p
    try:
        try:
            quant_pre_process(str(src_p), str(tmp_pre), skip_symbolic_shape=False)
            if tmp_pre.exists():
                model_for_quant = tmp_pre
        except Exception:
            try:
                quant_pre_process(str(src_p), str(tmp_pre), skip_symbolic_shape=True)
                if tmp_pre.exists():
                    model_for_quant = tmp_pre
            except Exception:
                model_for_quant = src_p

        def _run_quant(use_per_channel: bool) -> None:
            reader = _ArrayCalibrationReader(input_name=input_name, samples=samples_list)
            extra_opts: dict[str, Any] = {
                "ActivationSymmetric": bool(activation_symmetric),
                "WeightSymmetric": bool(weight_symmetric),
            }
            if calib_enum == CalibrationMethod.Percentile:
                extra_opts["CalibTensorRangeSymmetric"] = bool(activation_symmetric)
                extra_opts["CalibPercentile"] = float(percentile)

            quant_kwargs: dict[str, Any] = {
                "model_input": str(model_for_quant),
                "model_output": str(tmp_out),
                "calibration_data_reader": reader,
                "quant_format": fmt_enum,
                "activation_type": QuantType.QUInt8,
                "weight_type": QuantType.QInt8,
                "calibrate_method": calib_enum,
                "per_channel": use_per_channel,
                "op_types_to_quantize": ["Conv", "Gemm", "MatMul"],
                "extra_options": extra_opts,
            }
            if nodes_to_exclude:
                quant_kwargs["nodes_to_exclude"] = list(nodes_to_exclude)

            quantize_static(**quant_kwargs)
            sess = ort.InferenceSession(str(tmp_out), providers=["CPUExecutionProvider"])
            s0 = samples_list[0]
            probe = s0[np.newaxis, ...] if s0.ndim == 3 else s0[:1]
            sess.run(None, {sess.get_inputs()[0].name: probe})

        used_per_channel = bool(per_channel)
        try:
            _run_quant(used_per_channel)
        except Exception:
            if used_per_channel:
                used_per_channel = False
                _run_quant(False)
            else:
                raise

        os.replace(tmp_out, dst_p)
    finally:
        for p in (tmp_pre, tmp_out):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    actual_bytes = int(dst_p.stat().st_size) if dst_p.exists() else 0
    return {
        "onnx_path": str(dst_p),
        "quant_format": "QOperator" if fmt_enum == QuantFormat.QOperator else "QDQ",
        "calibrate_method": calibrate_method,
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "per_channel": used_per_channel,
        "nodes_excluded": list(nodes_to_exclude) if nodes_to_exclude else [],
        "n_nodes_excluded": len(nodes_to_exclude) if nodes_to_exclude else 0,
        "calibration_n": len(samples_list),
        "actual_onnx_size_bytes": actual_bytes,
        "actual_onnx_size_mb": float(actual_bytes / (1024.0 * 1024.0)),
    }


def quantize_onnx_dynamic_weights(
    fp32_path: str | pathlib.Path,
    int8_path: str | pathlib.Path,
    input_size: tuple[int, int] = (256, 256),
) -> dict[str, Any]:
    """
    Perform dynamic INT8 weight quantization (MatMul/Gemm/Conv weights) and verify
    CPU execution. Falls back to MatMul/Gemm if the local ORT version does not
    support dynamic Conv quantization.
    """
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src_p = pathlib.Path(fp32_path)
    dst_p = pathlib.Path(int8_path)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst_p.parent / f".tmp_{os.getpid()}_{dst_p.name}"
    probe = np.zeros((1, 3, int(input_size[0]), int(input_size[1])), dtype=np.float32)

    op_types_used = ["MatMul", "Gemm", "Conv"]
    try:
        try:
            quantize_dynamic(
                model_input=str(src_p),
                model_output=str(tmp_out),
                weight_type=QuantType.QInt8,
                op_types_to_quantize=op_types_used,
            )
            sess = ort.InferenceSession(str(tmp_out), providers=["CPUExecutionProvider"])
            sess.run(None, {sess.get_inputs()[0].name: probe})
        except Exception:
            op_types_used = ["MatMul", "Gemm"]
            quantize_dynamic(
                model_input=str(src_p),
                model_output=str(tmp_out),
                weight_type=QuantType.QInt8,
                op_types_to_quantize=op_types_used,
            )
            sess = ort.InferenceSession(str(tmp_out), providers=["CPUExecutionProvider"])
            sess.run(None, {sess.get_inputs()[0].name: probe})

        os.replace(tmp_out, dst_p)
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass

    actual_bytes = int(dst_p.stat().st_size) if dst_p.exists() else 0
    return {
        "onnx_path": str(dst_p),
        "quant_format": "DynamicWeights",
        "op_types_quantized": op_types_used,
        "weight_type": "QInt8",
        "actual_onnx_size_bytes": actual_bytes,
        "actual_onnx_size_mb": float(actual_bytes / (1024.0 * 1024.0)),
    }
