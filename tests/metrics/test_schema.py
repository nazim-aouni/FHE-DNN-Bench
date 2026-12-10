from fhe_dnn_bench.metrics.schema import Hardware, RunRecord, make_run_id
from fhe_dnn_bench.status import RunStatus


def test_run_id_is_stable_and_distinct():
    kw = dict(
        benchmark="tiny_mlp",
        variant={},
        compiler="heir",
        params_mode="auto",
        param_profile=None,
        backend="lattigo",
        threads=1,
    )
    assert make_run_id(**kw) == make_run_id(**kw)
    assert make_run_id(**kw) != make_run_id(**{**kw, "threads": 2})


def test_record_roundtrip(tmp_path):
    rec = RunRecord(
        run_id="x",
        benchmark="tiny_mlp",
        category="smoke",
        compiler="heir",
        backend="lattigo",
        params_mode="auto",
        hw=Hardware(cpu="test", threads=1),
        threads=1,
        status=RunStatus.OK,
    )
    path = rec.write(tmp_path)
    assert RunRecord.read(path) == rec
