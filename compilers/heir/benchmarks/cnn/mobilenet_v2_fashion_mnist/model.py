"""mobilenet_v2_fashion_mnist as linalg MLIR for HEIR, generated from the shared model graph (fhe_dnn_bench.models).

The architecture and weights come from benchmarks/cnn/mobilenet_v2_fashion_mnist.yaml; the translation is
in ../../heir_graph.py. The driver sets SPEC (the spec with its variant) before import.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from heir_graph import bind  # noqa: E402

emit_mlir, FUNC_NAME, INPUT_SHAPE, MIN_SLOT_COUNT = bind(globals()["SPEC"])
