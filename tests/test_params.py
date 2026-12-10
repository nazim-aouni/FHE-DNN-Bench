import pytest

from fhe_dnn_bench.params import (
    CKKSParams,
    is_probable_prime,
    list_profiles,
    load_profile,
    materialize_moduli,
    ntt_primes,
)


def test_profiles_load():
    assert {"P-small", "P-boot-A", "P-boot-B"} <= set(list_profiles())
    small = load_profile("P-small").params
    assert small.n == 8192 and small.levels == 4 and small.log_qp == 218
    assert load_profile("P-boot-A").params.dnum == 4
    assert load_profile("P-boot-B").params.dnum == 5


def test_unknown_profile():
    with pytest.raises(FileNotFoundError):
        load_profile("P-nope")


def test_scale_validation():
    with pytest.raises(ValueError):
        CKKSParams(log_n=13, log_q=[30, 30], log_scale=40)


def test_miller_rabin():
    assert is_probable_prime(2**61 - 1)
    assert not is_probable_prime(2**61 + 1)


def test_ntt_primes_are_ntt_friendly_and_distinct():
    primes = ntt_primes(40, 13, 5)
    assert len(set(primes)) == 5
    for q in primes:
        assert is_probable_prime(q) and q % (2 << 13) == 1
        assert q.bit_length() == 40  # never above the profile's bit budget


def test_materialize_moduli_no_duplicates():
    params = load_profile("P-small").params
    q, p = materialize_moduli(params)
    assert len(q) == 5 and len(p) == 1 and len(set(q + p)) == 6
    assert sum(x.bit_length() for x in q + p) == params.log_qp
