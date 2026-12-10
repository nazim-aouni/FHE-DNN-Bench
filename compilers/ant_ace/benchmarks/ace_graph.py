"""Shared model graph -> ONNX for ANT-ACE (nn-addon/onnx2air).

ANT-ACE's ONNX importer registers Add, AveragePool, Constant, Conv, Flatten, Gemm,
GlobalAveragePool, MaxPool, Mul, Relu, Reshape and Concat
(nn-addon/include/nn/onnx2air/air_stmt.h). BatchNorm is therefore folded into the
preceding layer, grouped convolutions are expanded, padded pools become convolutions,
and fixed-model activations are Mul/Add chains with constant tensors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fhe_dnn_bench.models import build_graph
from fhe_dnn_bench.models.onnx_export import EXPORTABLE, OnnxPolicy, export, io_shape
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import UnsupportedError

POLICY = OnnxPolicy(
    name="ant_ace",
    operators=frozenset({"Add", "AveragePool", "Conv", "Flatten", "Gemm", "GlobalAveragePool", "Mul",
                         "Concat", "Reshape"}),
    fold_batchnorm=True,
    expand_groups=True,
    padded_pool_as_conv=True,
)


def tensor_nchw(shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Runtime TENSOR layout, right-aligned like scripts/onnx2c.py."""
    shape = io_shape(shape)
    return tuple([1] * (4 - len(shape)) + list(shape))  # type: ignore[return-value]


def bind(spec: BenchSpec):
    """(export, INPUT_SHAPE, OUTPUT_SHAPE, TENSOR_NCHW) as the ANT-ACE driver expects."""
    graph = build_graph(spec)
    unsupported = graph.ops() - EXPORTABLE
    if unsupported:
        raise UnsupportedError(f"ant_ace: no ONNX operators for {sorted(unsupported)}")

    def export_model(weights: dict[str, np.ndarray], path: Path) -> Path:
        return export(graph, weights, POLICY, path)

    return export_model, io_shape(graph.input_shape), io_shape(graph.output_shape), tensor_nchw(graph.input_shape)
