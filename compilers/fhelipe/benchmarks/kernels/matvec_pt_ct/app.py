"""matvec_pt_ct as a Fhelipe app, generated from the shared model graph (fhe_dnn_bench.models).

The architecture and weights come from benchmarks/kernels/matvec_pt_ct.yaml; the translation is
in ../../fhelipe_graph.py. The driver passes the variant in FHE_BENCH_VARIANT.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fhelipe_graph import make_app  # noqa: E402

App = make_app("matvec_pt_ct")

if __name__ == "__main__":
    App.main()
