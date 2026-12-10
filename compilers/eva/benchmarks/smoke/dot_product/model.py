"""dot_product as an EVA vector program: elementwise product, then a rotate-and-add sum."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from eva import EvaProgram, Input, Output

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eva_linalg import vector  # noqa: E402

VEC_SIZE = 8
OUTPUT_LEN = 1
INPUT_SCALE = 40
OUTPUT_RANGE = 30


def build(weights: dict[str, np.ndarray]) -> EvaProgram:
    program = EvaProgram("dot_product", vec_size=VEC_SIZE)
    with program:
        x = Input("x")
        acc = x * vector(weights["w.weight"], VEC_SIZE)
        step = VEC_SIZE // 2
        while step:
            acc = acc + (acc << step)
            step //= 2
        Output("y", acc)
    program.set_input_scales(INPUT_SCALE)
    program.set_output_ranges(OUTPUT_RANGE)
    return program


def inputs(sample: np.ndarray) -> dict[str, list[float]]:
    return {"x": vector(np.asarray(sample).reshape(-1), VEC_SIZE)}


def output(values: dict[str, list[float]]) -> np.ndarray:
    return np.asarray(values["y"][:OUTPUT_LEN], dtype=np.float64)
