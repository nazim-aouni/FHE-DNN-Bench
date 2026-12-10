"""dot_product as an ONNX Gemm (8 -> 1). ANT-ACE's GEMM node takes three operands,
so a zero bias is supplied."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from onnx import helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onnx_utils import initializer, save_model  # noqa: E402

INPUT_SHAPE = (1, 8)
OUTPUT_SHAPE = (1, 1)
TENSOR_NCHW = (1, 1, 1, 8)


def export(weights: dict[str, np.ndarray], path: Path) -> Path:
    nodes = [helper.make_node("Gemm", ["input", "w.weight", "w.bias"], ["output"], transB=1)]
    inits = [
        initializer("w.weight", np.asarray(weights["w.weight"]).reshape(1, 8)),
        initializer("w.bias", np.zeros(1)),
    ]
    return save_model(nodes, INPUT_SHAPE, OUTPUT_SHAPE, inits, path, "dot_product")
