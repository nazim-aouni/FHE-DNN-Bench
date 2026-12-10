"""dot_product as ONNX for HElayers: a bias-free Gemm (8 -> 1)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from onnx import helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onnx_graph import save_model  # noqa: E402

INPUT_SHAPE = (1, 8)
OUTPUT_SHAPE = (1, 1)


def export(weights: dict[str, np.ndarray], path: Path) -> Path:
    nodes = [helper.make_node("Gemm", ["input", "w.weight"], ["output"], transB=1)]
    return save_model(nodes, INPUT_SHAPE, OUTPUT_SHAPE, {"w.weight": weights["w.weight"].reshape(1, 8)}, path)
