"""tiny_mlp as an EVA vector program (16 -> 8 -> 4, x^2 activation), vec_size 16."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from eva import EvaProgram, Input, Output

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eva_linalg import matvec, vector  # noqa: E402

VEC_SIZE = 16
OUTPUT_LEN = 4
INPUT_SCALE = 40
OUTPUT_RANGE = 30


def build(weights: dict[str, np.ndarray]) -> EvaProgram:
    program = EvaProgram("tiny_mlp", vec_size=VEC_SIZE)
    with program:
        x = Input("x")
        h = matvec(x, weights["fc1.weight"], VEC_SIZE) + vector(weights["fc1.bias"], VEC_SIZE)
        h = h * h
        y = matvec(h, weights["fc2.weight"], VEC_SIZE) + vector(weights["fc2.bias"], VEC_SIZE)
        Output("y", y)
    program.set_input_scales(INPUT_SCALE)
    program.set_output_ranges(OUTPUT_RANGE)
    return program


def inputs(sample: np.ndarray) -> dict[str, list[float]]:
    return {"x": vector(np.asarray(sample).reshape(-1), VEC_SIZE)}


def output(values: dict[str, list[float]]) -> np.ndarray:
    return np.asarray(values["y"][:OUTPUT_LEN], dtype=np.float64)
