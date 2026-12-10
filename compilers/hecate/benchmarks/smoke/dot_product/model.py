"""dot_product as a Hecate vector program: elementwise product, then a rotate-and-add sum."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hecate_linalg import plain, tile  # noqa: E402

FUNC_NAME = "dot_product"
VEC_SIZE = 8
OUTPUT_LEN = 1


def build(weights: dict[str, np.ndarray]) -> None:
    import hecate as hc

    @hc.func("c")
    def dot_product(x):
        acc = x * plain(weights["w.weight"], VEC_SIZE)
        step = VEC_SIZE // 2
        while step:
            acc = acc + acc.rotate(step)
            step //= 2
        return acc


def inputs(sample: np.ndarray) -> list[np.ndarray]:
    return [tile(sample, VEC_SIZE)]


def output(slots: np.ndarray) -> np.ndarray:
    return np.asarray(slots[0][:OUTPUT_LEN], dtype=np.float64)
