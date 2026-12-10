from fhe_dnn_bench.metrics.keys import (
    KeyInventory,
    distinct_rotations,
    key_memory_mib,
    switching_key_bytes,
)
from fhe_dnn_bench.params import CKKSParams


def test_switching_key_formula():
    # 2 * dnum * N * primes * 8 B
    assert switching_key_bytes(log_n=13, dnum=4, num_primes_qp=6) == 2 * 4 * 8192 * 6 * 8


def test_key_memory_counts_all_keys():
    params = CKKSParams(log_n=13, log_q=[50, 30, 30, 30, 30], log_p=[48], log_scale=30)
    inv = KeyInventory(relin=1, rotation=3, bootstrapping=0)
    per_key = 2 * params.dnum * 8192 * params.num_primes_qp * 8
    assert params.dnum == 5
    assert key_memory_mib(inv, params) == per_key * 4 / (1 << 20)


def test_distinct_rotations():
    assert distinct_rotations([1, 2, 2, 0, 4097], slots=4096) == 2
