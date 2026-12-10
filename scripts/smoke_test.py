#!/usr/bin/env python3
"""Run the smoke benchmark on every compiler (or the ones given). Exits non-zero on failure.

tiny_mlp is tried first; dot_product is the fallback. Used by CI inside each
compiler image (--local), and on a workstation with --docker.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import typer
from _cli import setup_logging

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.harness import Job
from fhe_dnn_bench.orchestrate import ExecOptions, default_params_for, execute
from fhe_dnn_bench.registry import load_registry
from fhe_dnn_bench.status import RunStatus

log = logging.getLogger("smoke_test")
app = typer.Typer(add_completion=False, help=__doc__)
SMOKE_BENCHMARKS = ("tiny_mlp", "dot_product")


def smoke(compiler: str, opts: ExecOptions, runs: int) -> bool:
    entry = load_registry().get(compiler)
    base = Job(compiler=compiler, bench="", params=default_params_for(compiler),
               backend=entry.backends[0], runs=runs, warmup=0, timeout_s=1800)  # fmt: skip
    for bench in SMOKE_BENCHMARKS:
        record = execute(replace(base, bench=bench), opts)
        bits = None if record.precision_bits is None else round(record.precision_bits, 1)
        log.info("%s / %s: %s (precision %s bits)", compiler, bench, record.status.value, bits)
        if record.status is RunStatus.OK:
            return True
        log.warning("%s / %s failed: %s", compiler, bench, (record.error or "")[:500])
    return False


@app.command()
def main(
    compiler: list[str] = typer.Option(None, help="Compiler(s) to test; default: all."),
    docker: bool = typer.Option(
        False, "--docker/--local", help="Default --local (inside an image)."
    ),
    runs: int = typer.Option(1, min=1, help="Timed runs per benchmark."),
    out: Path = typer.Option(REPO_ROOT / "results" / "smoke"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    setup_logging(verbose)
    names = compiler or load_registry().names()
    opts = ExecOptions(out_dir=out, docker=docker, force=True)
    results = {name: smoke(name, opts, runs) for name in names}
    for name, ok in results.items():
        typer.echo(f"{name:10s} {'PASS' if ok else 'FAIL'}")
    raise typer.Exit(code=0 if all(results.values()) else 1)


if __name__ == "__main__":
    app()
