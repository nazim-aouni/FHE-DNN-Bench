"""Shared model graph -> ONNX for HElayers (NeuralNetPlain.init_from_files).

Operators accepted by the pinned pyhelayers wheel (checked by importing small ONNX
models): Conv (with groups), BatchNormalization, AveragePool (with padding), Gemm,
MatMul with a constant, Mul and Add (tensor or constant), Concat, Flatten and
Identity. GlobalAveragePool and Relu are rejected, so global pooling is an
AveragePool over the whole map and fixed-model activations are Mul/Add chains.
HElayers' ONNX networks have no encrypted x encrypted matrix product, so attention
and logistic-regression training are refused.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fhe_dnn_bench.models import build_graph
from fhe_dnn_bench.models.onnx_export import EXPORTABLE, OnnxPolicy, export, io_shape
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import UnsupportedError

POLICY = OnnxPolicy(
    name="helayers",
    operators=frozenset({"Add", "AveragePool", "BatchNormalization", "Concat", "Conv", "Flatten", "Gemm",
                         "Identity", "MatMul", "Mul"}),
    fold_batchnorm=False,
    expand_groups=False,
    padded_pool_as_conv=False,
    scalar_constants=True,
)


def bind(spec: BenchSpec):
    """(export, INPUT_SHAPE, OUTPUT_SHAPE) as the HElayers driver expects."""
    graph = build_graph(spec)
    unsupported = graph.ops() - EXPORTABLE
    if unsupported:
        raise UnsupportedError(f"helayers: no ONNX operators for {sorted(unsupported)}")

    def export_model(weights: dict[str, np.ndarray], path: Path) -> Path:
        return export(graph, weights, POLICY, path)

    return export_model, io_shape(graph.input_shape), io_shape(graph.output_shape)
