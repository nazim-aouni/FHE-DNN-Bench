"""tiny_mlp as a Hecate vector program (16 -> 8 -> 4, x^2 activation), vector size 16."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hecate_linalg import matvec, plain, tile  # noqa: E402

FUNC_NAME = "tiny_mlp"
VEC_SIZE = 16
OUTPUT_LEN = 4


def build(weights: dict[str, np.ndarray]) -> None:
    """Register the traced function with the Hecate frontend."""
    import hecate as hc

    @hc.func("c")
    def tiny_mlp(x):
        h = matvec(x, weights["fc1.weight"], VEC_SIZE) + plain(weights["fc1.bias"], VEC_SIZE)
        h = h * h
        return matvec(h, weights["fc2.weight"], VEC_SIZE) + plain(weights["fc2.bias"], VEC_SIZE)


def inputs(sample: np.ndarray) -> list[np.ndarray]:
    return [tile(sample, VEC_SIZE)]


def output(slots: np.ndarray) -> np.ndarray:
    return np.asarray(slots[0][:OUTPUT_LEN], dtype=np.float64)
