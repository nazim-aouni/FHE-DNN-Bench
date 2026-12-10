import json

from fhe_dnn_bench.metrics.normalized import load_per_op_costs, microbench_path, normalized_cost


def test_normalized_cost_and_missing_ops():
    cost = normalized_cost(
        {"rot": 10, "ctct_mul": 2, "bts": 0, "add": 5}, {"rot": 0.1, "ctct_mul": 0.5}
    )
    assert cost.seconds == 10 * 0.1 + 2 * 0.5
    assert cost.missing_ops == ("add",)
    assert not cost.complete


def test_load_per_op_costs(tmp_path):
    path = microbench_path("lattigo", "P-small", tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"ops": {"rot": {"median_s": 0.25}}}))
    assert load_per_op_costs("lattigo", "P-small", tmp_path) == {"rot": 0.25}
    assert load_per_op_costs("lattigo", "P-none", tmp_path) is None
