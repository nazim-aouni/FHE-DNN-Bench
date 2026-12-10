"""swin_tiny_cifar10 as a torch module for Concrete ML, generated from the shared model graph (fhe_dnn_bench.models).

The architecture and weights come from benchmarks/transformer/swin_tiny_cifar10.yaml; the translation is
in ../../cml_graph.py. The driver sets SPEC (the spec with its variant) before import.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cml_graph import bind  # noqa: E402

build, to_input = bind(globals()["SPEC"])
