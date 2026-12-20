#!/usr/bin/env python3
"""Convert the Orion Table 2 networks to the shared model graph (for the other compilers).

Run in the Orion environment ($SCRATCH/envs/fhe-orion), which has PyTorch and Orion's
model classes. For each Table 2 spec it builds the reference cache if missing (inputs and
exact outputs, as for Orion) and writes data/models/<id>-graph-<hash>.npz, which the
ANT-ACE, Fhelipe and Orbit implementations read with NumPy only.

    python scripts/export_table2_graphs.py            # all 13
    python scripts/export_table2_graphs.py --spec t2_mlp_mnist --check
"""

from __future__ import annotations

import sys
import time

import numpy as np
import typer

from fhe_dnn_bench.models import orion_graph, orion_native
from fhe_dnn_bench.spec import Category, find_spec, iter_specs

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    spec: list[str] = typer.Option(None, "--spec", help="Spec id (repeatable); default all 13."),
    force: bool = typer.Option(False, help="Convert again even if cached."),
    check: bool = typer.Option(False, help="Compare the graph's output with the exact network."),
) -> None:
    ids = spec or [s.id for s in iter_specs() if s.category is Category.ORION_TABLE2]
    failed = []
    for sid in ids:
        s = find_spec(sid)
        t0 = time.monotonic()
        try:
            path = orion_graph.export(s, force=force)
            msg = f"{sid}: {path.name}"
            if check:
                from fhe_dnn_bench.models.reference import forward

                g, p = orion_graph.load(s)
                c = orion_native.load_cached(s)
                y = forward(g, p, c["inputs"])
                err = np.abs(y - c["outputs"])
                bits = -np.log2(max(float(err.mean()), 1e-30))
                same = bool((y.argmax(-1) == c["outputs"].argmax(-1)).all())
                msg += (
                    f"  polynomial-only error: max {err.max():.2e}, mean {bits:.1f} bits,"
                    f" argmax {'same' if same else 'DIFFERENT'}"
                )
            print(f"{msg}  ({time.monotonic() - t0:.0f} s)", flush=True)
        except Exception as exc:  # report every spec, then fail
            print(f"{sid}: FAILED {type(exc).__name__}: {exc}", flush=True)
            failed.append(sid)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    app()
