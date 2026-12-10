#!/usr/bin/env python3
"""Run benchmarks on one compiler and write one RunRecord per configuration.

Example:
    python scripts/run_compiler.py --compiler heir --bench tiny_mlp \\
        --params auto,fixed:P-small --threads 1,N --runs 5 --docker
"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import typer
from _cli import LOG_DIR, setup_logging

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.hardware import resolve_threads
from fhe_dnn_bench.harness import Job
from fhe_dnn_bench.orchestrate import ExecOptions, execute, expand_params, select_specs
from fhe_dnn_bench.registry import load_registry
from fhe_dnn_bench.status import RunStatus

log = logging.getLogger("run_compiler")
app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    compiler: str = typer.Option(..., help="Registry name, e.g. heir, orion, ant_ace, fhelipe."),
    bench: str = typer.Option(None, help="Benchmark id (e.g. tiny_mlp)."),
    category: str = typer.Option(None, help="Run every benchmark of a category instead."),
    params: str = typer.Option("auto", help="Comma list of auto | fixed:<profile>."),
    backend: str = typer.Option(None, help="Backend; default: the compiler's first backend."),
    threads: str = typer.Option("1", help="Comma list of thread counts; N = all physical cores."),
    runs: int = typer.Option(5, min=1, help="Timed runs (>= 5 for reported results)."),
    warmup: int = typer.Option(1, min=0),
    timeout: float = typer.Option(3600.0, help="Per-step timeout in seconds."),
    track: str = typer.Option("fixed-model", help="fixed-model | open."),
    docker: bool = typer.Option(True, "--docker/--local", help="Run inside the compiler image."),
    out: Path = typer.Option(REPO_ROOT / "results" / "raw", help="Folder for RunRecords."),
    force: bool = typer.Option(False, help="Re-run configurations that already have a record."),
    memory_limit: str = typer.Option(None, help="Container memory cap, e.g. 64g."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    setup_logging(verbose, LOG_DIR / f"run_compiler-{datetime.now():%Y%m%d-%H%M%S}.log")
    if (bench is None) == (category is None):
        raise typer.BadParameter("give exactly one of --bench or --category")
    entry = load_registry().get(compiler)
    opts = ExecOptions(out_dir=out, docker=docker, force=force, memory_limit=memory_limit)
    base = Job(
        compiler=compiler, bench="", runs=runs, warmup=warmup, timeout_s=timeout, track=track
    )
    if runs < 5:
        log.warning("fewer than 5 timed runs: results are for testing only")

    failures = 0
    for spec in select_specs(bench, category):
        for p in expand_params(params.split(",")):
            for t in (resolve_threads(x) for x in threads.split(",")):
                job = replace(
                    base, bench=spec.id, params=p, backend=backend or entry.backends[0], threads=t
                )
                record = execute(job, opts)
                log.info("%s -> %s", record.run_id, record.status.value)
                failures += record.status not in (RunStatus.OK, RunStatus.UNSUPPORTED)
    raise typer.Exit(code=1 if failures else 0)


if __name__ == "__main__":
    app()
