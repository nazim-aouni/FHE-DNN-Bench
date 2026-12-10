"""activation_poly as an EVA vector program, generated from the shared model graph (fhe_dnn_bench.models).

The architecture and weights come from benchmarks/kernels/activation_poly.yaml; the translation is
in ../../eva_graph.py. The driver sets SPEC (the spec with its variant) before import.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eva_graph import bind  # noqa: E402
from eva_graph import INPUT_SCALE, OUTPUT_RANGE  # noqa: E402,F401

build, inputs, output = bind(globals()["SPEC"])
