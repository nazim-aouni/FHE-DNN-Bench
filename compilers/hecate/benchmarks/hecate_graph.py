"""Shared model graph -> Hecate traced function, through the generic single-ciphertext
vector lowering (fhe_dnn_bench.models.vector).

Values of n slots are tiled across the SEAL HEVM's 2^14 slots (period n), so left
rotations stay cyclic within each tile, as in benchmarks/smoke/hecate_linalg.py. The
public SEAL runtime has 13 levels and no real bootstrapping.
"""

from __future__ import annotations

import numpy as np

from fhe_dnn_bench.models import build_graph
from fhe_dnn_bench.models import vector as V
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import UnsupportedError

#: Slot count of the SEAL HEVM runtime (N = 2^15).
SLOTS = 1 << 14


class HecateOps:
    def rotate(self, x, k):
        return x.rotate(int(k))

    def mul(self, x, y):
        return x * y

    def mul_plain(self, x, v):
        import hecate as hc

        return x * hc.Plain(np.asarray(v, dtype=np.float64))

    def add(self, x, y):
        return x + y

    def add_plain(self, x, v):
        import hecate as hc

        return x + hc.Plain(np.asarray(v, dtype=np.float64))

    def mul_scalar(self, x, c):
        return x * float(c)

    def add_scalar(self, x, c):
        return x + float(c)


def bind(spec: BenchSpec):
    """(FUNC_NAME, build, inputs, output) as the Hecate driver expects."""
    graph = build_graph(spec)
    n = V.slots_needed(graph)
    if n > SLOTS:
        raise UnsupportedError(f"hecate: needs {n} slots in one ciphertext (SEAL HEVM has {SLOTS})")
    tile = SLOTS // n
    out_size = int(np.prod(graph.output_shape))
    in_size = int(np.prod(graph.input_shape))
    func_name = spec.id

    def build(weights: dict[str, np.ndarray]) -> None:
        import hecate as hc

        g, p = V.prepare(graph, weights)

        def body(x):
            return V.VectorProgram(g, p, n, HecateOps(), tile=tile).run(x)

        body.__name__ = func_name
        body.__qualname__ = func_name
        hc.func("c")(body)

    def inputs(sample: np.ndarray) -> list[np.ndarray]:
        v = np.zeros(n)
        v[:in_size] = np.asarray(sample, dtype=np.float64).reshape(-1)
        return [np.tile(v, tile)]

    def output(slots: np.ndarray) -> np.ndarray:
        return np.asarray(slots[0][:out_size], dtype=np.float64)

    return func_name, build, inputs, output
