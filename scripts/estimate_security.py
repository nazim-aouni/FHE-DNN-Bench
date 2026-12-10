#!/usr/bin/env python3
"""Re-estimate security with the lattice-estimator and update the records in place.

Runs inside docker/security (SageMath). Every parameter profile is estimated,
and every RunRecord with a full modulus chain gets its params.sec_* fields
replaced by the estimator's result.

    docker run --rm -v "$PWD:/bench" fhe-dnn-bench/security:latest
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer
from _cli import setup_logging

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.metrics.schema import RunRecord
from fhe_dnn_bench.metrics.security import estimate
from fhe_dnn_bench.params import CKKSParams, list_profiles, load_profile

log = logging.getLogger("estimate_security")
app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    raw: Path = typer.Option(REPO_ROOT / "results" / "raw"),
    out: Path = typer.Option(REPO_ROOT / "results" / "security_profiles.json"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    setup_logging(verbose)
    profiles = {}
    for name in list_profiles():
        est = estimate(load_profile(name).params)
        profiles[name] = {"bits": est.bits, "method": est.method, "note": est.note}
        log.info("%s: %s bits (%s)", name, est.bits, est.method)
    out.write_text(json.dumps(profiles, indent=2))

    updated = 0
    for path in sorted(raw.rglob("*.json")):
        record = RunRecord.read(path)
        p = record.params
        if not (p.log_n and p.log_q):
            continue  # compiler did not expose its full chain; stays unverified
        params = CKKSParams(
            log_n=p.log_n,
            log_q=p.log_q,
            log_p=p.log_p or [],
            log_scale=p.scale_bits or min(p.log_q),
            secret_hamming_weight=p.h,
        )
        est = estimate(params)
        if est.method != "lattice-estimator":
            continue
        record.params.sec_bits, record.params.sec_method = est.bits, est.method
        record.params.sec_flagged = est.flagged
        record.params.sec_verdict = est.verdict
        record.write(path.parent)
        updated += 1
    log.info("updated %d records", updated)


if __name__ == "__main__":
    app()
