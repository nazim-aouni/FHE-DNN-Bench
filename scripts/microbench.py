#!/usr/bin/env python3
"""Measure per-op costs on the reference backend for each parameter profile.

The results feed the normalized cost (utils/metrics/normalized.py). The
reference library is Lattigo, driven through Orion's bindings; run it inside
the Orion image:

    docker run --rm -v "$PWD:/bench" --entrypoint python fhe-dnn-bench/orion:latest \\
        scripts/microbench.py --profile P-small --profile P-boot-A
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import typer
from _cli import setup_logging

from fhe_dnn_bench.hardware import apply_thread_env, describe
from fhe_dnn_bench.metrics.normalized import MICROBENCH_DIR, microbench_path
from fhe_dnn_bench.params import load_profile
from fhe_dnn_bench.registry import load_driver_class

log = logging.getLogger("microbench")
app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    profile: list[str] = typer.Option(["P-small"], help="Parameter profile(s)."),
    driver: str = typer.Option("orion", help="Driver providing the reference backend."),
    backend: str = typer.Option("lattigo"),
    repeats: int = typer.Option(20, min=3),
    threads: int = typer.Option(1, min=1),
    out: Path = typer.Option(MICROBENCH_DIR),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    setup_logging(verbose)
    apply_thread_env(threads)
    ref = load_driver_class(driver)()
    for name in profile:
        params = load_profile(name).params
        samples = ref.microbenchmark(params, backend, repeats)
        ops = {}
        for op, values in samples.items():
            arr = np.asarray(values)
            q1, med, q3 = np.percentile(arr, [25, 50, 75])
            ops[op] = {"median_s": float(med), "iqr_s": float(q3 - q1), "repeats": len(arr)}
        path = microbench_path(backend, name, out)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": backend,
            "driver": driver,
            "profile": name,
            "threads": threads,
            "hw": describe(threads).model_dump(),
            "ops": ops,
        }
        path.write_text(json.dumps(payload, indent=2))
        log.info("wrote %s", path)


if __name__ == "__main__":
    app()
