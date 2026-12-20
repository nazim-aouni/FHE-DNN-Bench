"""Host-side orchestration shared by scripts/run_compiler.py, run_all.py and smoke_test.py.

Expands requests into Jobs, skips what is already recorded (resumability),
pre-checks support, and launches the harness locally or in the compiler's
container, strictly one timed job at a time.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import yaml

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.driver_base import ParamsMode
from fhe_dnn_bench.hardware import cpu_list_for, describe, resolve_threads
from fhe_dnn_bench.harness import Job
from fhe_dnn_bench.metrics.schema import RunRecord
from fhe_dnn_bench.params import load_profile
from fhe_dnn_bench.registry import load_driver_class, load_registry
from fhe_dnn_bench.spec import BenchSpec, find_spec, iter_specs
from fhe_dnn_bench.status import RunStatus, UnsupportedError

log = logging.getLogger("fhe_dnn_bench.orchestrate")

IMAGE_PREFIX = os.environ.get("FHE_BENCH_IMAGE_PREFIX", "fhe-dnn-bench")
CONTAINER_ROOT = "/bench"
CONTAINER_RESULTS = "/results"
#: Wall-clock limit for a whole job (compile + warm-up + timed runs), in units of --timeout.
TIMEOUT_MARGIN = 2.0


@dataclass(frozen=True)
class ExecOptions:
    out_dir: Path = REPO_ROOT / "results" / "raw"
    docker: bool = True
    image_prefix: str = IMAGE_PREFIX
    force: bool = False
    memory_limit: str | None = None  # e.g. "64g"
    first_cpu: int = 0


def image_name(compiler: str, prefix: str = IMAGE_PREFIX) -> str:
    return f"{prefix}/{compiler}:latest"


def select_specs(bench: str | None = None, category: str | None = None) -> list[BenchSpec]:
    if bench:
        return [find_spec(bench)]
    specs = iter_specs()
    return [s for s in specs if category is None or s.category.value == category]


#: Sweep params value meaning "the spec's own profile" (its default_profile, fixed).
SPEC_PROFILE = "spec"


def expand_params(values: Iterable[str]) -> list[str]:
    out = []
    for value in values:
        value = value.strip()
        if value == SPEC_PROFILE:
            out.append(value)
            continue
        if value != "auto" and not value.startswith("fixed:"):
            raise ValueError(f"bad params value '{value}' (use auto, spec or fixed:<profile>)")
        if value.startswith("fixed:"):
            load_profile(value.split(":", 1)[1])  # fail early on typos
        out.append(value)
    return out


def precheck(job: Job) -> str | None:
    """Return a reason if the job cannot run, without starting any container."""
    try:
        driver = load_driver_class(job.compiler)()
        spec = find_spec(job.bench)
        profile = load_profile(job.profile_name) if job.profile_name else None
        driver.validate_request(spec, job.params_mode, profile, job.backend)
    except UnsupportedError as exc:
        return str(exc)
    if job.track == "open":
        # Every implementation is the fixed-model network; an open-track run would
        # repeat it exactly. Add per-compiler open-track implementations first.
        return "no open-track implementation (the code is the fixed-model network)"
    if spec.status != "ready":
        return f"{spec.id}: spec status is '{spec.status}' (weights or reference outputs pending)"
    return None


def _scheme_of(job: Job) -> str:
    try:
        driver = load_driver_class(job.compiler)()
        return driver.scheme_for(find_spec(job.bench))
    except Exception:
        return "ckks"


def write_status_record(job: Job, status: RunStatus, error: str, out_dir: Path) -> RunRecord:
    record = RunRecord(
        run_id=job.run_id(),
        benchmark=job.bench,
        category=find_spec(job.bench).category.value,
        variant=job.variant,
        track=job.track,
        scheme=_scheme_of(job),
        compiler=job.compiler,
        compiler_commit=load_registry().get(job.compiler).commit,
        backend=job.backend,
        params_mode=job.params_mode.value,
        param_profile=job.profile_name,
        hw=describe(job.threads),
        threads=job.threads,
        status=status,
        error=error,
    )
    record.write(out_dir)
    return record


def harness_args(job: Job, out_dir: str) -> list[str]:
    return [
        "--compiler", job.compiler,
        "--bench", job.bench,
        "--params", job.params,
        "--backend", job.backend,
        "--threads", str(job.threads),
        "--runs", str(job.runs),
        *(["--max-runs", str(job.max_runs)] if job.max_runs else []),
        *(["--min-time", str(job.min_time_s)] if job.min_time_s else []),
        "--warmup", str(job.warmup),
        "--timeout", str(job.timeout_s or 0),
        "--track", job.track,
        "--variant", json.dumps(job.variant),
        "--out", out_dir,
    ]  # fmt: skip


def build_command(job: Job, opts: ExecOptions) -> list[str]:
    cpus = cpu_list_for(job.threads, opts.first_cpu)
    if opts.docker:
        if shutil.which("docker") is None:
            raise RuntimeError("docker not found; use --local inside a compiler image")
        cmd = [
            "docker", "run", "--rm",
            f"--cpuset-cpus={cpus}",
            "-v", f"{REPO_ROOT}:{CONTAINER_ROOT}",
            "-v", f"{opts.out_dir.resolve()}:{CONTAINER_RESULTS}",
        ]  # fmt: skip
        if opts.memory_limit:
            cmd += [f"--memory={opts.memory_limit}", f"--memory-swap={opts.memory_limit}"]
        return [
            *cmd,
            "--entrypoint", "python",
            image_name(job.compiler, opts.image_prefix),
            "-m", "fhe_dnn_bench.harness",
            *harness_args(job, f"{CONTAINER_RESULTS}/{job.compiler}"),
        ]  # fmt: skip
    prefix = ["taskset", "-c", cpus] if shutil.which("taskset") else []
    return [
        *prefix,
        sys.executable,
        "-m",
        "fhe_dnn_bench.harness",
        *harness_args(job, str(record_dir(opts.out_dir, job.compiler))),
    ]


RESULTS_LOG = "results.jsonl"
#: Exit codes of a process killed by SIGKILL: -9 directly, 137 through a shell or container.
KILLED_CODES = (-9, 137)


def record_dir(out_dir: Path, compiler: str) -> Path:
    """Folder holding one compiler's records: ``<out_dir>/<compiler>/``."""
    return out_dir / compiler


def summarize(record: RunRecord) -> str:
    """One-line summary of a record for the progress log."""
    parts = [record.status.value]
    if record.latency_s is not None:
        parts.append(f"latency {record.latency_s.median:.3g} s")
    if record.precision_bits is not None:
        parts.append(f"{record.precision_bits:.1f} bits")
    if record.passed is not None:
        parts.append("pass" if record.passed else "below threshold")
    if record.error and record.status is not RunStatus.OK:
        parts.append(record.error.splitlines()[0][:120])
    return ", ".join(parts)


def append_result(record: RunRecord, out_dir: Path) -> None:
    """Append a finished record to its compiler's ``results.jsonl`` (one JSON per line).

    The file grows as the sweep progresses and can be read at any time; the
    per-run JSON files stay the source of truth (resuming and aggregation use
    them). After a ``--force`` rerun a run_id can appear twice: the last line wins.
    """
    folder = record_dir(out_dir, record.compiler)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / RESULTS_LOG).open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def existing_record(job: Job, out_dir: Path) -> Path | None:
    """Path of a recorded run, in the per-compiler folder or the older flat layout."""
    for path in (
        record_dir(out_dir, job.compiler) / f"{job.run_id()}.json",
        out_dir / f"{job.run_id()}.json",
    ):
        if path.exists():
            return path
    return None


def execute(job: Job, opts: ExecOptions) -> RunRecord:
    """Run one job (skipping it if a record exists) and return its record.

    The record is written to ``<out_dir>/<compiler>/<run_id>.json`` and appended to
    ``<out_dir>/<compiler>/results.jsonl`` as soon as the job ends.
    """
    found = existing_record(job, opts.out_dir)
    if found is not None and not opts.force:
        log.info("skip (recorded): %s", job.run_id())
        return RunRecord.read(found)
    record = _run(job, opts)
    append_result(record, opts.out_dir)
    log.info("result: %s -> %s", record.run_id, summarize(record))
    return record


def _run(job: Job, opts: ExecOptions) -> RunRecord:
    folder = record_dir(opts.out_dir, job.compiler)
    reason = precheck(job)
    if reason:
        log.info("unsupported: %s (%s)", job.run_id(), reason)
        return write_status_record(job, RunStatus.UNSUPPORTED, reason, folder)

    cmd = build_command(job, opts)
    log.info("run: %s", " ".join(cmd))
    folder.mkdir(parents=True, exist_ok=True)
    wall_limit = job.timeout_s * TIMEOUT_MARGIN if job.timeout_s else None
    try:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, timeout=wall_limit, check=False)
    except subprocess.TimeoutExpired:
        return write_status_record(job, RunStatus.TIMEOUT, f"exceeded {wall_limit:.0f}s", folder)
    path = folder / f"{job.run_id()}.json"
    if not path.exists():
        if proc.returncode in KILLED_CODES:
            # SIGKILL with no record: the kernel or Slurm OOM killer (cgroup limit).
            return write_status_record(
                job, RunStatus.OOM, f"killed (exit {proc.returncode}), out of memory", folder
            )
        return write_status_record(
            job, RunStatus.RUN_FAIL, f"harness wrote no record (exit {proc.returncode})", folder
        )
    return RunRecord.read(path)


# --- sweeps --------------------------------------------------------------------


def _variants(spec: BenchSpec, mode: str) -> list[dict[str, Any]]:
    if mode == "base":
        return [dict(spec.base_variant)]
    if mode == "ofat":
        return spec.variant_points()
    raise ValueError(f"unknown variants mode '{mode}'")


def _backends(compiler: str, setting: str | list[str], same_backend: list[str]) -> list[str]:
    caps = load_driver_class(compiler)().capabilities()
    if setting == "native":
        chosen = list(caps.backends)
    else:
        chosen = [b for b in setting if b in caps.backends]
    # Same-backend runs: keep shared libraries first so cross-compiler comparisons line up.
    return sorted(set(chosen), key=lambda b: (b not in same_backend, b))


def _timeout(sweep: dict[str, Any]) -> float | None:
    """`timeout_s` from a sweep; null or 0 means no limit (default 3600 s)."""
    value = sweep.get("timeout_s", 3600)
    return float(value) if value else None


def _bench_entries(sweep: dict[str, Any]) -> list[tuple[BenchSpec, list[dict[str, Any]] | None]]:
    """Benchmarks of a sweep, each with explicit variants or None (use `variants:`).

    An entry is a spec id, or ``{id: <spec id>, variant: {...}}`` to run one chosen
    variant point (e.g. ResNet-18 at the Tiny-ImageNet resolution).
    """
    if "benchmarks" not in sweep:
        cats = set(sweep.get("categories") or [])
        return [(s, None) for s in iter_specs() if not cats or s.category.value in cats]
    entries: list[tuple[BenchSpec, list[dict[str, Any]] | None]] = []
    for item in sweep["benchmarks"]:
        if isinstance(item, str):
            entries.append((find_spec(item), None))
        else:
            spec = find_spec(item["id"])
            entries.append((spec, [{**spec.base_variant, **item.get("variant", {})}]))
    return entries


def expand_sweep(sweep: dict[str, Any]) -> Iterator[Job]:
    compilers = sweep.get("compilers") or load_registry().names()
    entries = _bench_entries(sweep)
    params = expand_params(sweep.get("params", ["auto"]))
    threads = [resolve_threads(t) for t in sweep.get("threads", [1])]
    tracks = sweep.get("tracks", ["fixed-model"])
    base = Job(
        compiler="",
        bench="",
        runs=int(sweep.get("runs", 5)),
        max_runs=int(sweep["max_runs"]) if sweep.get("max_runs") else None,
        min_time_s=float(sweep.get("min_time_s", 0.0)),
        warmup=int(sweep.get("warmup", 1)),
        timeout_s=_timeout(sweep),
    )
    for compiler in compilers:
        backends = _backends(
            compiler, sweep.get("backends", "native"), sweep.get("same_backend", [])
        )
        for (spec, chosen), p, backend, t, track in product(
            entries, params, backends, threads, tracks
        ):
            if p == SPEC_PROFILE:
                if not spec.default_profile:
                    raise ValueError(f"{spec.id}: params 'spec' needs a default_profile")
                p = f"fixed:{spec.default_profile}"
            # A spec may override the run protocol (e.g. a single inference for ImageNet).
            proto = spec.protocol or {}
            for variant in chosen or _variants(spec, sweep.get("variants", "base")):
                yield replace(
                    base,
                    runs=int(proto.get("runs", base.runs)),
                    max_runs=int(proto["max_runs"]) if "max_runs" in proto else base.max_runs,
                    min_time_s=float(proto.get("min_time_s", base.min_time_s)),
                    warmup=int(proto.get("warmup", base.warmup)),
                    compiler=compiler,
                    bench=spec.id,
                    params=p,
                    backend=backend,
                    threads=t,
                    track=track,
                    variant=variant if variant != spec.base_variant else {},
                )


def load_sweep(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        return yaml.safe_load(fh)


def default_params_for(compiler: str) -> str:
    """Smoke tests prefer the shared P-small profile when the compiler accepts fixed params."""
    caps = load_driver_class(compiler)().capabilities()
    return "fixed:P-small" if ParamsMode.FIXED in caps.params_modes else "auto"
