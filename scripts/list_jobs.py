#!/usr/bin/env python3
"""List a sweep's jobs for Slurm submission: index, run id, compiler, benchmark, memory.

One tab-separated line per job that can run (precheck passed). Jobs a compiler does not
support are not listed (they are never submitted); their reason goes to stderr and, with
--record-unsupported OUT, into an "unsupported" record in OUT/<compiler>/ so the result
tables show the remark in place of a result.

    python scripts/list_jobs.py <sweep.yaml> [--record-unsupported results/raw]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from fhe_dnn_bench.orchestrate import (
    append_result,
    existing_record,
    expand_sweep,
    load_sweep,
    precheck,
    record_dir,
    write_status_record,
)
from fhe_dnn_bench.status import RunStatus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep", type=Path)
    ap.add_argument("--record-unsupported", type=Path, metavar="OUT")
    args = ap.parse_args()
    sweep = load_sweep(args.sweep)
    mem = (yaml.safe_load(args.sweep.read_text()) or {}).get("slurm_mem", {})
    for i, job in enumerate(expand_sweep(sweep)):
        reason = precheck(job)
        if reason:
            print(f"not submitted {job.run_id()}: {reason}", file=sys.stderr)
            out = args.record_unsupported
            if out is not None and existing_record(job, out) is None:
                folder = record_dir(out, job.compiler)
                folder.mkdir(parents=True, exist_ok=True)
                rec = write_status_record(job, RunStatus.UNSUPPORTED, reason, folder)
                append_result(rec, out)
            continue
        m = mem.get(job.bench, mem.get("default", "64G"))
        print(f"{i}\t{job.run_id()}\t{job.compiler}\t{job.bench}\t{m}")


if __name__ == "__main__":
    main()
