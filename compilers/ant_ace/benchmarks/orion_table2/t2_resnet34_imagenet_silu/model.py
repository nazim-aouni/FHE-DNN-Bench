"""t2_resnet34_imagenet_silu (Orion Table 2) as ONNX for ANT-ACE.

The network is Orion's, with the spec's weights and Orion's activation polynomials,
converted to the shared model graph by fhe_dnn_bench.models.orion_graph (run
scripts/export_table2_graphs.py first); the ONNX translation is in ../../ace_graph.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ace_graph import bind  # noqa: E402

export, INPUT_SHAPE, OUTPUT_SHAPE, TENSOR_NCHW = bind(globals()["SPEC"])
