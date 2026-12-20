"""Immutable runner: compile once, warm up, time N runs, write one RunRecord.

Runs inside the compiler's container (or locally with --local). It is kept
separate from the drivers, mirroring the harness/submission split of the
FHE.org Benchmarking Suite. Every outcome, including failures, yields a record.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.driver_base import Artifact, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.hardware import apply_thread_env, describe
from fhe_dnn_bench.metrics import keys as keys_m
from fhe_dnn_bench.metrics import memory as mem_m
from fhe_dnn_bench.metrics import normalized as norm_m
from fhe_dnn_bench.metrics import precision as precision_m
from fhe_dnn_bench.metrics import security as sec_m
from fhe_dnn_bench.metrics import timing as time_m
from fhe_dnn_bench.metrics.opcounts import OpCounts, cross_check
from fhe_dnn_bench.metrics.precision import PrecisionReport, accuracy_delta_pp
from fhe_dnn_bench.metrics.schema import (
    ActualParams,
    ClientCost,
    Latency,
    Ops,
    RunRecord,
    make_run_id,
)
from fhe_dnn_bench.params import ParamProfile, load_profile
from fhe_dnn_bench.reference import SUPPORTED_OPS, reference_outputs
from fhe_dnn_bench.registry import load_driver_class, load_registry
from fhe_dnn_bench.spec import BenchSpec, find_spec
from fhe_dnn_bench.status import BenchError, RunStatus, UnsupportedError
from fhe_dnn_bench.weights import DATA_DIR, download, file_sha256

log = logging.getLogger("fhe_dnn_bench.harness")

NORMALIZATION_REFERENCE = os.environ.get("FHE_BENCH_REFERENCE_BACKEND", "lattigo")


@dataclass(frozen=True)
class Job:
    compiler: str
    bench: str
    params: str = "auto"  # "auto" | "fixed:<profile>"
    backend: str = "lattigo"
    threads: int = 1
    runs: int = time_m.MIN_TIMED_RUNS  # minimum number of timed runs
    max_runs: int | None = None  # None: exactly `runs`
    min_time_s: float = 0.0  # keep adding runs until the timed runs reach this much time
    warmup: int = 1
    timeout_s: float | None = 3600.0  # None: no time limit
    track: str = "fixed-model"
    variant: dict[str, Any] = field(default_factory=dict)

    @property
    def params_mode(self) -> ParamsMode:
        return ParamsMode.FIXED if self.params.startswith("fixed") else ParamsMode.AUTO

    @property
    def profile_name(self) -> str | None:
        if self.params_mode is ParamsMode.FIXED:
            _, _, name = self.params.partition(":")
            if not name:
                raise ValueError("fixed params need a profile: 'fixed:<profile>'")
            return name
        return None

    def run_id(self) -> str:
        return make_run_id(
            benchmark=self.bench,
            variant=self.variant,
            compiler=self.compiler,
            params_mode=self.params_mode.value,
            param_profile=self.profile_name,
            backend=self.backend,
            threads=self.threads,
            track=self.track,
        )


def load_reference(spec: BenchSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (inputs, reference outputs, labels or None) for a spec."""
    if spec.torch_model is not None:
        from fhe_dnn_bench.models import orion_native

        inputs, outputs = orion_native.reference(spec)
        return inputs, outputs, None
    if spec.architecture is not None and spec.weights_generator and spec.inputs_generator:
        from fhe_dnn_bench.models import ensure_cached, model_reference

        ensure_cached(spec)  # in a child process, so calibration does not inflate peak RAM
        inputs, outputs = model_reference(spec)
        return inputs, outputs, None
    if (
        spec.weights_generator
        and spec.inputs_generator
        and all(layer.op in SUPPORTED_OPS for layer in spec.layers)
    ):
        inputs, outputs = reference_outputs(spec)
        return inputs, outputs, None
    if spec.reference_outputs_url and spec.reference_outputs_sha256:
        path = DATA_DIR / "reference" / f"{spec.id}.npz"
        if not path.exists() or file_sha256(path) != spec.reference_outputs_sha256:
            download(spec.reference_outputs_url, path, spec.reference_outputs_sha256)
        with np.load(path) as npz:
            labels = npz["labels"] if "labels" in npz.files else None
            return npz["inputs"], npz["outputs"], labels
    raise UnsupportedError(f"{spec.id}: reference outputs not published yet (status={spec.status})")


def _mean_precision_bits(mean_abs_error: float) -> float | None:
    """The Orion paper's precision: −log2 of the mean absolute error."""
    if not np.isfinite(mean_abs_error):
        return None
    return (
        precision_m.PRECISION_CAP_BITS
        if mean_abs_error == 0
        else min(-float(np.log2(mean_abs_error)), precision_m.PRECISION_CAP_BITS)
    )


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _ops_model(counts: OpCounts | None) -> Ops | None:
    return Ops(**counts.as_dict()) if counts is not None else None


def _actual_params(artifact: Artifact) -> ActualParams:
    p = artifact.params
    if p is None:
        # Some compilers expose only part of their parameters (e.g. no P chain).
        rep = artifact.metadata.get("reported_params") or {}
        if not rep:
            return ActualParams()
        est = sec_m.partial_check(rep["log_n"], rep.get("min_log_q")) if rep.get("log_n") else None
        note = rep.get("security_note")
        return ActualParams(
            N=rep.get("N"),
            log_n=rep.get("log_n"),
            L=rep.get("mul_depth"),
            scale_bits=rep.get("scale_bits"),
            h=rep.get("h"),
            sec_bits=None,
            sec_method=f"{est.method}: {est.note}"
            if est
            else f"unverified: {note or 'no parameters'}",
            sec_flagged=True if est is None else est.flagged,
            sec_verdict="unverified" if est is None else est.verdict,
            reported=rep,  # everything the compiler exposed, verbatim
        )
    est = sec_m.estimate(p)
    return ActualParams(
        N=p.n,
        log_n=p.log_n,
        logQP=p.log_qp,
        log_q=p.log_q,
        log_p=p.log_p,
        L=p.levels,
        levels_after_bts=artifact.levels_after_bts,
        dnum=p.dnum,
        scale_bits=p.log_scale,
        h=p.secret_hamming_weight,
        sec_bits=est.bits,
        sec_method=f"{est.method}{': ' + est.note if est.note else ''}",
        sec_flagged=est.flagged,
        sec_verdict=est.verdict,
    )


class Harness:
    def __init__(self, job: Job, out_dir: Path, driver: DriverBase | None = None) -> None:
        self.job = job
        self.out_dir = out_dir
        self.driver = driver

    def _make_driver(self) -> DriverBase:
        if self.driver is None:
            cls = load_driver_class(self.job.compiler)
            self.driver = cls(timeout_s=self.job.timeout_s)
        return self.driver

    def _scheme(self, spec: BenchSpec | None) -> str:
        try:
            driver = self._make_driver()
        except Exception:
            return "ckks"
        if spec is not None:
            try:
                return driver.scheme_for(spec)
            except BenchError:
                pass
        return driver.capabilities().schemes[0]

    def _base_record(self, spec: BenchSpec | None) -> dict[str, Any]:
        job = self.job
        try:
            entry = load_registry().get(job.compiler)
            commit = entry.commit
        except (KeyError, FileNotFoundError):
            commit = None
        cpu_list = None
        if hasattr(os, "sched_getaffinity"):
            cpus = sorted(os.sched_getaffinity(0))
            cpu_list = ",".join(map(str, cpus)) if len(cpus) <= 64 else f"{len(cpus)} cpus"
        return {
            "run_id": job.run_id(),
            "benchmark": job.bench,
            "category": spec.category.value if spec else "unknown",
            "variant": job.variant,
            "track": job.track,
            "scheme": self._scheme(spec),
            "compiler": job.compiler,
            "compiler_commit": commit,
            "backend": job.backend,
            "params_mode": job.params_mode.value,
            "param_profile": job.profile_name,
            "hw": describe(job.threads, cpu_list),
            "threads": job.threads,
        }

    def execute(self) -> RunRecord:
        job = self.job
        apply_thread_env(job.threads)
        spec: BenchSpec | None = None
        try:
            spec = find_spec(job.bench)
            if job.variant:
                spec = spec.model_copy(
                    update={"base_variant": {**spec.base_variant, **job.variant}}
                )
            base = self._base_record(spec)
            record = self._execute(spec, base)
        except BenchError as exc:
            base = self._base_record(spec)
            error = str(exc) + (f"\n{exc.log}" if exc.log else "")
            record = RunRecord(**base, status=exc.status, error=error)
        except Exception as exc:
            base = self._base_record(spec)
            log.exception("harness error")
            record = RunRecord(
                **base,
                status=RunStatus.RUN_FAIL,
                error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}",
            )
        path = record.write(self.out_dir)
        log.info("wrote %s (%s)", path, record.status.value)
        return record

    def _execute(self, spec: BenchSpec, base: dict[str, Any]) -> RunRecord:
        job = self.job
        driver = self._make_driver()
        profile: ParamProfile | None = load_profile(job.profile_name) if job.profile_name else None
        driver.validate_request(spec, job.params_mode, profile, job.backend)
        inputs, reference, labels = load_reference(spec)

        start = time.perf_counter()
        artifact = driver.compile(spec, job.params_mode, profile, job.backend)
        compile_s = (
            artifact.compile_s if artifact.compile_s is not None else time.perf_counter() - start
        )
        compile_peak_gib = (artifact.compile_peak_ram_mib or 0) / 1024 or None
        compile_status = time_m.CompileGate(job.timeout_s).verdict(compile_s, compile_peak_gib)
        if compile_status != "ok":
            return RunRecord(
                **base,
                status=RunStatus(compile_status),
                compile_s=compile_s,
                compile_status=compile_status,
                params=_actual_params(artifact),
            )

        for _ in range(job.warmup):
            driver.run(artifact, inputs, job.threads)
        runs: list[RawRun] = []
        max_runs = max(job.max_runs or job.runs, job.runs)
        timed_start = time.perf_counter()
        while not time_m.enough_runs(
            len(runs), time.perf_counter() - timed_start, job.runs, max_runs, job.min_time_s
        ):
            runs.append(driver.run(artifact, inputs, job.threads))
        return self._assemble(spec, base, artifact, runs, reference, labels, compile_s)

    def _assemble(
        self,
        spec: BenchSpec,
        base: dict[str, Any],
        artifact: Artifact,
        runs: list[RawRun],
        reference: np.ndarray,
        labels: np.ndarray | None,
        compile_s: float,
    ) -> RunRecord:
        job = self.job
        first = runs[0]
        latency = time_m.summarize([r.timings["eval_s"] for r in runs], min_runs=1)
        # Quality over every timed run: CKKS noise differs from run to run, and the
        # reported precision is the worst case over all runs and samples.
        all_outputs = []
        for r in runs:
            out = np.asarray(r.outputs, dtype=np.float64)
            if out.size != reference.size:
                raise BenchError(f"output size {out.size} != reference size {reference.size}")
            all_outputs.append(out.reshape(reference.shape))
        outputs = all_outputs[0]
        quality = PrecisionReport.compute(
            np.concatenate(all_outputs), np.concatenate([reference] * len(all_outputs))
        )

        params = _actual_params(artifact)
        if first.key_bytes is not None:  # measured size of the keys the runtime generated
            key_mib = mem_m.to_mib(first.key_bytes)
        elif first.keys is not None and artifact.params is not None:
            key_mib = keys_m.key_memory_mib(first.keys, artifact.params)
        else:
            key_mib = None
        rot_keys = first.keys.rotation if first.keys is not None else artifact.rot_keys

        dynamic, static = first.dynamic_ops, artifact.static_ops
        crosscheck = None
        if dynamic is not None and static is not None:
            cc = cross_check(dynamic, static)
            crosscheck = {
                "agree": cc.agree,
                "mismatches": cc.mismatches,
                "compared": list(cc.compared),
            }
        counts = dynamic or static
        normalized = None
        # Per-op reference costs are CKKS (Lattigo) costs; other schemes are not normalized.
        if counts is not None and base["scheme"] == "ckks":
            profile = job.profile_name or spec.default_profile
            costs = norm_m.load_per_op_costs(NORMALIZATION_REFERENCE, profile) if profile else None
            if costs is not None:
                normalized = norm_m.normalized_cost(
                    counts.as_dict(), costs, NORMALIZATION_REFERENCE
                )

        peaks = [r.peak_ram_mib for r in runs if r.peak_ram_mib] + [
            artifact.compile_peak_ram_mib or 0
        ]
        peak_ram = max(peaks) if any(peaks) else mem_m.read_cgroup_peak()

        min_bits = spec.pass_criteria.precision_threshold(base["scheme"])
        # Thresholds are on absolute precision (the usual CKKS convention); specs with
        # small outputs set higher thresholds. rel_precision_bits is reported alongside.
        passed = min_bits is None or quality.precision_bits >= min_bits
        status = RunStatus.OK if passed else RunStatus.WRONG_OUTPUT
        error = None
        if not passed:
            error = f"precision {quality.precision_bits:.2f} < {min_bits} bits"
        extra: dict[str, Any] = {"artifact": artifact.metadata}
        io = [r.timings["io_s"] for r in runs if "io_s" in r.timings]
        if io:
            # Orion's disk mode loads keys and diagonals during inference: report the
            # latency with and without that I/O.
            extra["io_s"] = time_m.summarize(io, min_runs=1).as_dict()
            extra["latency_excl_io_s"] = time_m.summarize(
                [r.timings["eval_s"] - r.timings["io_s"] for r in runs], min_runs=1
            ).as_dict()
        if first.dynamic_ops is not None and "rot_lt" in first.dynamic_ops.total:
            ops_total = first.dynamic_ops.total
            # Inside linear transforms (the paper's "# Rots") and explicit ones (e.g. sums).
            extra["rotations_lt"] = int(ops_total.get("rot_lt", 0))
            extra["rotations"] = int(ops_total.get("rot", 0) + ops_total.get("rot_lt", 0))
        if normalized is not None and not normalized.complete:
            # A sum that leaves out ops is a lower bound, not a cost: keep it aside.
            extra["normalized_cost_lower_bound_s"] = normalized.seconds

        return RunRecord(
            **{**base, "params": params},
            backend_version=artifact.backend_version,
            status=status,
            error=error,
            compile_s=compile_s,
            compile_status="ok",
            latency_s=Latency(**latency.as_dict()),
            samples_per_batch=first.samples_per_batch,
            amortized_s=time_m.amortized(latency.median, first.samples_per_batch),
            client=ClientCost(
                keygen_s=_median([r.timings["keygen_s"] for r in runs if "keygen_s" in r.timings]),
                encrypt_s=_median(
                    [r.timings["encrypt_s"] for r in runs if "encrypt_s" in r.timings]
                ),
                decrypt_s=_median(
                    [r.timings["decrypt_s"] for r in runs if "decrypt_s" in r.timings]
                ),
                ct_in_bytes=first.ct_in_bytes,
                ct_out_bytes=first.ct_out_bytes,
            ),
            rot_keys=rot_keys,
            key_mib=key_mib,
            peak_ram_mib=peak_ram,
            plaintext_weights_mib=(
                mem_m.to_mib(first.plaintext_weights_bytes)
                if first.plaintext_weights_bytes
                else None
            ),
            ops=_ops_model(counts),
            ops_static=_ops_model(static) if dynamic is not None else None,
            ops_source=counts.source if counts else None,
            ops_crosscheck=crosscheck,
            ops_per_layer={k: dict(v) for k, v in counts.per_layer.items()} if counts else None,
            levels_consumed=counts.levels_consumed if counts else None,
            normalized_cost_s=normalized.seconds if normalized and normalized.complete else None,
            normalized_reference=normalized.reference if normalized else None,
            normalized_missing_ops=list(normalized.missing_ops) if normalized else None,
            precision_bits=quality.precision_bits,
            rel_precision_bits=quality.rel_precision_bits,
            mean_precision_bits=_mean_precision_bits(quality.mean_abs_error),
            max_abs_error=quality.max_abs_error,
            mean_abs_error=quality.mean_abs_error,
            argmax_agreement=quality.argmax_agreement,
            acc_delta_pp=accuracy_delta_pp(outputs, reference, labels)
            if labels is not None
            else None,
            n_eval_samples=int(reference.shape[0]),
            passed=passed,
            extra=extra,
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run one benchmark configuration and write a RunRecord."
    )
    p.add_argument("--compiler", required=True)
    p.add_argument("--bench", required=True)
    p.add_argument("--params", default="auto", help="auto | fixed:<profile>")
    p.add_argument("--backend", default="lattigo")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--runs", type=int, default=time_m.MIN_TIMED_RUNS, help="Minimum timed runs.")
    p.add_argument("--max-runs", type=int, default=None, help="Maximum timed runs.")
    p.add_argument("--min-time", type=float, default=0.0, help="Target total timed seconds.")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--timeout", type=float, default=3600.0, help="Seconds; 0 = no limit.")
    p.add_argument("--track", default="fixed-model", choices=["fixed-model", "open"])
    p.add_argument("--variant", default="{}", help="JSON object, e.g. '{\"depth\": 32}'")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "raw")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    job = Job(
        compiler=args.compiler,
        bench=args.bench,
        params=args.params,
        backend=args.backend,
        threads=args.threads,
        runs=args.runs,
        max_runs=args.max_runs,
        min_time_s=args.min_time,
        warmup=args.warmup,
        timeout_s=args.timeout or None,
        track=args.track,
        variant=json.loads(args.variant),
    )
    record = Harness(job, args.out).execute()
    print(json.dumps({"run_id": record.run_id, "status": record.status.value}))
    return 0 if record.status in (RunStatus.OK, RunStatus.UNSUPPORTED) else 1


if __name__ == "__main__":
    raise SystemExit(main())
