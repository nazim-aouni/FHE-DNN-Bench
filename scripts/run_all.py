#!/usr/bin/env python3
"""Expand a sweep (compilers x benchmarks x variants x params x backends x threads x tracks),
run it one timed job at a time, resume from existing records, then aggregate.

Run full sweeps on a dedicated node, not on hosted CI runners.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime
from pathlib import Path

import typer
from _cli import LOG_DIR, setup_logging

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.orchestrate import ExecOptions, execute, expand_sweep, load_sweep, summarize

log = logging.getLogger("run_all")
app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    sweep: Path = typer.Option(REPO_ROOT / "configs" / "sweeps" / "full.yaml", exists=True),
    compiler: list[str] = typer.Option(
        None, "--compiler", help="Only these compilers (repeatable); default: all in the sweep."
    ),
    docker: bool = typer.Option(True, "--docker/--local"),
    out: Path = typer.Option(REPO_ROOT / "results" / "raw"),
    force: bool = typer.Option(False, help="Ignore existing records."),
    dry_run: bool = typer.Option(False, help="List the jobs without running them."),
    index: int = typer.Option(
        None, help="Run only the job at this position (0-based), e.g. $SLURM_ARRAY_TASK_ID."
    ),
    count: bool = typer.Option(False, "--count", help="Print the number of jobs and exit."),
    memory_limit: str = typer.Option(None, help="Container memory cap, e.g. 64g."),
    aggregate: bool = typer.Option(True, help="Run aggregate.py at the end."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    setup_logging(verbose, LOG_DIR / f"run_all-{datetime.now():%Y%m%d-%H%M%S}.log")
    jobs = list(expand_sweep(load_sweep(sweep)))
    if compiler:
        jobs = [j for j in jobs if j.compiler in set(compiler)]
    if count:
        typer.echo(len(jobs))
        return
    log.info("sweep %s: %d jobs", sweep.name, len(jobs))
    if index is not None:
        if not 0 <= index < len(jobs):
            log.info("index %d: no job (the sweep has %d)", index, len(jobs))
            return
        jobs = [jobs[index]]
    if dry_run:
        for job in jobs:
            typer.echo(job.run_id())
        return

    opts = ExecOptions(out_dir=out, docker=docker, force=force, memory_limit=memory_limit)
    statuses: Counter[str] = Counter()
    for i, job in enumerate(jobs, 1):
        # Sequential on purpose: concurrent timed jobs on one node distort each other.
        record = execute(job, opts)
        statuses[record.status.value] += 1
        log.info("[%d/%d] %s -> %s", i, len(jobs), record.run_id, summarize(record))
    log.info("done: %s", dict(statuses))

    if aggregate:
        from aggregate import aggregate as run_aggregate

        run_aggregate(out, REPO_ROOT / "results" / "aggregated")


if __name__ == "__main__":
    app()
