"""activation_poly as a Hecate traced function, generated from the shared model graph (fhe_dnn_bench.models).

The architecture and weights come from benchmarks/kernels/activation_poly.yaml; the translation is
in ../../hecate_graph.py. The driver sets SPEC (the spec with its variant) before import.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hecate_graph import bind  # noqa: E402

FUNC_NAME, build, inputs, output = bind(globals()["SPEC"])
