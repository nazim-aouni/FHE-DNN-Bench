import importlib.util
import json
import sys

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.harness import Harness, Job
from fhe_dnn_bench.metrics.schema import RunRecord
from fhe_dnn_bench.orchestrate import (
    ExecOptions,
    build_command,
    execute,
    expand_sweep,
    load_sweep,
    precheck,
)
from fhe_dnn_bench.status import RunStatus

from .test_harness import FakeDriver


def test_smoke_sweep_expansion():
    jobs = list(expand_sweep(load_sweep(REPO_ROOT / "configs" / "sweeps" / "smoke.yaml")))
    sweep = load_sweep(REPO_ROOT / "configs" / "sweeps" / "smoke.yaml")
    assert {j.compiler for j in jobs} == set(sweep["compilers"])
    assert len({j.run_id() for j in jobs}) == len(jobs)


def test_full_sweep_uses_one_factor_at_a_time_variants():
    jobs = [j for j in expand_sweep(load_sweep(REPO_ROOT / "configs" / "sweeps" / "full.yaml"))
            if j.compiler == "heir" and j.bench == "resnet20_cifar10" and j.threads == 1
            and j.params == "auto" and j.track == "fixed-model"]  # fmt: skip
    spec_points = 1 + 4 + 2 + 2  # base + depth + width + activation alternatives
    assert len(jobs) == spec_points


def test_precheck_reasons():
    assert precheck(Job(compiler="orion", bench="tiny_mlp", params="auto")) is not None
    assert precheck(Job(compiler="eva", bench="resnet20_cifar10")) is not None  # unsupported
    assert precheck(Job(compiler="heir", bench="tiny_mlp")) is None


def test_execute_skips_and_records_unsupported(tmp_path):
    opts = ExecOptions(out_dir=tmp_path, docker=False)
    rec = execute(Job(compiler="orion", bench="tiny_mlp", params="auto"), opts)
    assert rec.status is RunStatus.UNSUPPORTED
    assert (tmp_path / "orion" / f"{rec.run_id}.json").is_file()
    again = execute(Job(compiler="orion", bench="tiny_mlp", params="auto"), opts)
    assert again == rec  # resumed from disk
    lines = (tmp_path / "orion" / "results.jsonl").read_text().splitlines()
    assert len(lines) == 1  # appended once, not again when resumed
    assert RunRecord.model_validate_json(lines[0]) == rec


def test_execute_resumes_from_the_flat_layout(tmp_path):
    job = Job(compiler="orion", bench="tiny_mlp", params="auto")
    rec = execute(job, ExecOptions(out_dir=tmp_path / "new", docker=False))
    rec.write(tmp_path / "old")  # a record from before the per-compiler folders
    again = execute(job, ExecOptions(out_dir=tmp_path / "old", docker=False))
    assert again == rec and not (tmp_path / "old" / "orion").exists()


def test_docker_command_pins_cpus_and_mounts(monkeypatch, tmp_path):
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr("fhe_dnn_bench.hardware.allowed_cpus", lambda: list(range(8)))
    cmd = build_command(
        Job(compiler="heir", bench="tiny_mlp", threads=4), ExecOptions(out_dir=tmp_path)
    )
    assert "--cpuset-cpus=0-3" in cmd and "fhe-dnn-bench/heir:latest" in cmd
    assert cmd[cmd.index("--threads") + 1] == "4"


def _load_script(name):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_aggregate_tables_and_plots(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "agg"
    Harness(
        Job(compiler="heir", bench="tiny_mlp", params="fixed:P-small"), raw, FakeDriver(2**-20)
    ).execute()
    Harness(Job(compiler="heir", bench="dot_product"), raw, FakeDriver(fail_compile=True)).execute()
    df = _load_script("aggregate").aggregate(raw, out)
    assert len(df) == 2
    assert (out / "runs.parquet").is_file() and (out / "summary.csv").is_file()
    matrix = (out / "support_matrix.csv").read_text()
    assert "tiny_mlp" in matrix and "ok" in matrix
    assert (out / "plots" / "support_matrix.png").is_file()
    assert json.loads(df.iloc[0]["variant"]) == {}


def test_open_track_is_not_run_twice():
    assert "open-track" in precheck(Job(compiler="heir", bench="tiny_mlp", track="open"))


def test_sigkill_without_record_is_oom(tmp_path, monkeypatch):
    class Done:
        returncode = 137

    monkeypatch.setattr("subprocess.run", lambda *a, **k: Done())
    rec = execute(
        Job(compiler="heir", bench="tiny_mlp"), ExecOptions(out_dir=tmp_path, docker=False)
    )
    assert rec.status is RunStatus.OOM


def test_sweep_entries_with_a_chosen_variant_and_no_time_limit():
    sweep = {
        "compilers": ["orion"],
        "benchmarks": [{"id": "resnet18_cifar10", "variant": {"resolution": 64}}],
        "params": ["fixed:P-boot-A"],
        "backends": ["lattigo"],
        "threads": [1],
        "tracks": ["fixed-model"],
        "max_runs": 30,
        "timeout_s": None,
    }
    jobs = list(expand_sweep(sweep))
    assert jobs[0].bench == "resnet18_cifar10" and jobs[0].variant == {"resolution": 64}
    assert all(j.timeout_s is None and j.max_runs == 30 for j in jobs)


def test_table2_sweep_uses_each_specs_profile_and_protocol():
    sweep = load_sweep(REPO_ROOT / "configs" / "sweeps" / "orion-table2.yaml")
    jobs = {j.bench: j for j in expand_sweep(sweep)}
    assert len(jobs) == 13
    assert jobs["t2_mlp_mnist"].params == "fixed:orion-mnist"
    assert jobs["t2_lenet5_mnist"].params == "fixed:orion-lenet"
    assert jobs["t2_vgg16_cifar10_relu"].params == "fixed:orion-resnet"
    # ImageNet rows: one inference, no warm-up (spec protocol); the others: the sweep's.
    big = jobs["t2_resnet50_imagenet_silu"]
    assert (big.runs, big.max_runs, big.warmup) == (1, 1, 0)
    small = jobs["t2_resnet20_cifar10_silu"]
    assert (small.runs, small.max_runs, small.warmup, small.min_time_s) == (5, 30, 1, 60.0)
    assert all(precheck(j) is None for j in jobs.values())
    assert set(sweep["slurm_mem"]) - {"default"} <= set(jobs)
