"""t2_resnet34_imagenet_silu (Orion Table 2) as a Fhelipe app.

The network is Orion's, with the spec's weights and Orion's activation polynomials,
converted to the shared model graph by fhe_dnn_bench.models.orion_graph (run
scripts/export_table2_graphs.py first); the translation is in ../../fhelipe_graph.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fhelipe_graph import make_app  # noqa: E402

App = make_app("t2_resnet34_imagenet_silu")

if __name__ == "__main__":
    App.main()
