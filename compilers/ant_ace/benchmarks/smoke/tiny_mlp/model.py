"""tiny_mlp as an ONNX graph for ANT-ACE: Gemm -> Mul(x, x) -> Gemm."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from onnx import helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onnx_utils import initializer, save_model  # noqa: E402

INPUT_SHAPE = (1, 16)
OUTPUT_SHAPE = (1, 4)
TENSOR_NCHW = (1, 1, 1, 16)  # runtime TENSOR layout, right-aligned like scripts/onnx2c.py


def export(weights: dict[str, np.ndarray], path: Path) -> Path:
    nodes = [
        helper.make_node("Gemm", ["input", "fc1.weight", "fc1.bias"], ["h1"], transB=1),
        helper.make_node("Mul", ["h1", "h1"], ["a1"]),
        helper.make_node("Gemm", ["a1", "fc2.weight", "fc2.bias"], ["output"], transB=1),
    ]
    inits = [initializer(k, v) for k, v in weights.items()]
    return save_model(nodes, INPUT_SHAPE, OUTPUT_SHAPE, inits, path, "tiny_mlp")
