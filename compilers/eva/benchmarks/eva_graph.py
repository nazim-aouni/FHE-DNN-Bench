"""Shared model graph -> EVA program, through the generic single-ciphertext vector lowering
(fhe_dnn_bench.models.vector): one EVA Input of vec_size n, sparse linear maps by the
diagonal method (baby-step giant-step), elementwise arithmetic for the activations.

EVA has no bootstrapping, so a program is only feasible when its multiplicative depth fits
EVA's largest modulus chain; values must fit in n <= 2^15 slots.
"""

from __future__ import annotations

import numpy as np

from fhe_dnn_bench.models import build_graph
from fhe_dnn_bench.models import vector as V
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import UnsupportedError

MAX_SLOTS = 1 << 15
INPUT_SCALE = 40
OUTPUT_RANGE = 30


class EvaOps:
    def rotate(self, x, k):
        return x << int(k)

    def mul(self, x, y):
        return x * y

    def mul_plain(self, x, v):
        return x * [float(t) for t in v]

    def add(self, x, y):
        return x + y

    def add_plain(self, x, v):
        return x + [float(t) for t in v]

    def mul_scalar(self, x, c):
        return x * float(c)

    def add_scalar(self, x, c):
        return x + float(c)


def bind(spec: BenchSpec):
    """(build, inputs, output) as the EVA driver expects."""
    graph = build_graph(spec)
    n = V.slots_needed(graph)
    if n > MAX_SLOTS:
        raise UnsupportedError(f"eva: needs {n} slots in one ciphertext (max {MAX_SLOTS})")
    out_size = int(np.prod(graph.output_shape))
    in_size = int(np.prod(graph.input_shape))

    def build(weights: dict[str, np.ndarray]):
        from eva import EvaProgram, Input, Output

        g, p = V.prepare(graph, weights)
        program = EvaProgram(spec.id, vec_size=n)
        with program:
            y = V.VectorProgram(g, p, n, EvaOps()).run(Input("x"))
            Output("y", y)
        program.set_input_scales(INPUT_SCALE)
        program.set_output_ranges(OUTPUT_RANGE)
        return program

    def inputs(sample: np.ndarray) -> dict[str, list[float]]:
        v = [0.0] * n
        v[:in_size] = [float(t) for t in np.asarray(sample).reshape(-1)]
        return {"x": v}

    def output(values: dict[str, list[float]]) -> np.ndarray:
        return np.asarray(values["y"][:out_size], dtype=np.float64)

    return build, inputs, output
