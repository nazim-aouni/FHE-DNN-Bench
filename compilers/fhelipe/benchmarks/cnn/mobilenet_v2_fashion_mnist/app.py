"""mobilenet_v2_fashion_mnist as a Fhelipe app, generated from the shared model graph (fhe_dnn_bench.models).

The architecture and weights come from benchmarks/cnn/mobilenet_v2_fashion_mnist.yaml; the translation is
in ../../fhelipe_graph.py. The driver passes the variant in FHE_BENCH_VARIANT.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fhelipe_graph import make_app  # noqa: E402

App = make_app("mobilenet_v2_fashion_mnist")

if __name__ == "__main__":
    App.main()
