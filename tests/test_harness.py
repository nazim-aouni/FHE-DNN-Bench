"""End-to-end harness behaviour with an in-memory fake driver."""

import numpy as np
import pytest

from fhe_dnn_bench.driver_base import Artifact, Capabilities, DriverBase, ParamsMode, RawRun
from fhe_dnn_bench.harness import Harness, Job
from fhe_dnn_bench.metrics.keys import KeyInventory
from fhe_dnn_bench.metrics.opcounts import Op, OpCounts
from fhe_dnn_bench.reference import reference_outputs
from fhe_dnn_bench.spec import find_spec
from fhe_dnn_bench.status import CompileError, RunStatus


class FakeDriver(DriverBase):
    name = "heir"  # reuse a real support matrix

    def __init__(self, noise=0.0, fail_compile=False):
        super().__init__()
        self.noise, self.fail_compile = noise, fail_compile

    def capabilities(self):
        return Capabilities(backends=("lattigo",), params_modes=(ParamsMode.AUTO, ParamsMode.FIXED))

    def compile(self, bench_spec, params_mode, params_profile, backend):
        if self.fail_compile:
            raise CompileError("boom")
        static = OpCounts(source="static:fake")
        static.add(Op.ROTATE, 3)
        return Artifact(
            compiler="heir",
            benchmark=bench_spec.id,
            backend=backend,
            params_mode=params_mode,
            profile=None,
            workdir=self.workdir,
            params=params_profile.params if params_profile else None,
            compile_s=0.1,
            static_ops=static,
            rot_keys=3,
        )

    def run(self, artifact, inputs, threads):
        _, ref = reference_outputs(find_spec(artifact.benchmark))
        dyn = OpCounts(source="dynamic:fake")
        dyn.add(Op.ROTATE, 3)
        return RawRun(
            outputs=ref + self.noise,
            timings={"eval_s": 0.01, "encrypt_s": 0.001},
            dynamic_ops=dyn,
            keys=KeyInventory(rotation=3),
        )


def test_ok_record(tmp_path):
    job = Job(compiler="heir", bench="tiny_mlp", params="fixed:P-small", runs=5)
    rec = Harness(job, tmp_path, FakeDriver(noise=2**-20)).execute()
    assert rec.status is RunStatus.OK and rec.passed
    assert abs(rec.precision_bits - 20) < 1e-6
    assert rec.latency_s.runs == 5 and rec.ops.rot == 3 and rec.ops_crosscheck["agree"]
    assert rec.params.N == 8192 and rec.params.sec_flagged is False
    assert rec.key_mib > 0
    assert (tmp_path / f"{rec.run_id}.json").is_file()


def test_wrong_output_is_a_result(tmp_path):
    job = Job(compiler="heir", bench="tiny_mlp", params="fixed:P-small")
    rec = Harness(job, tmp_path, FakeDriver(noise=0.01)).execute()
    assert rec.status is RunStatus.WRONG_OUTPUT and not rec.passed


def test_compile_failure_is_recorded(tmp_path):
    rec = Harness(
        Job(compiler="heir", bench="tiny_mlp"), tmp_path, FakeDriver(fail_compile=True)
    ).execute()
    assert rec.status is RunStatus.COMPILE_FAIL and "boom" in rec.error


def test_unsupported_benchmark_is_recorded(tmp_path):
    rec = Harness(Job(compiler="heir", bench="bootstrap"), tmp_path, FakeDriver()).execute()
    assert rec.status is RunStatus.UNSUPPORTED


def test_job_profile_parsing():
    assert Job(compiler="x", bench="y", params="fixed:P-boot-A").profile_name == "P-boot-A"
    assert Job(compiler="x", bench="y").params_mode is ParamsMode.AUTO
    np.testing.assert_equal(Job(compiler="x", bench="y").variant, {})


def test_relative_precision_is_reported(tmp_path):
    job = Job(compiler="heir", bench="tiny_mlp", params="fixed:P-small")
    rec = Harness(job, tmp_path, FakeDriver(noise=2**-20)).execute()
    scale = float(np.max(np.abs(reference_outputs(find_spec("tiny_mlp"))[1])))
    assert rec.rel_precision_bits == pytest.approx(20 + np.log2(scale))


def test_incomplete_normalized_cost_is_kept_aside(tmp_path, monkeypatch):
    costs = {"rot": 0.5}
    monkeypatch.setattr("fhe_dnn_bench.metrics.normalized.load_per_op_costs", lambda *a: costs)
    job = Job(compiler="heir", bench="tiny_mlp", params="fixed:P-small")
    rec = Harness(job, tmp_path, FakeDriver()).execute()
    assert rec.normalized_cost_s == 1.5  # 3 rotations, nothing else counted

    costs.pop("rot")
    rec = Harness(job, tmp_path, FakeDriver()).execute()
    assert rec.normalized_cost_s is None and rec.normalized_missing_ops == ["rot"]
    assert rec.extra["normalized_cost_lower_bound_s"] == 0.0


def test_cheap_configurations_get_more_runs(tmp_path):
    job = Job(compiler="heir", bench="tiny_mlp", params="fixed:P-small", max_runs=12, min_time_s=60)
    rec = Harness(job, tmp_path, FakeDriver()).execute()
    assert rec.latency_s.runs == 12  # each fake run takes microseconds: capped by max_runs
    assert rec.latency_s.ci_low <= rec.latency_s.median <= rec.latency_s.ci_high
