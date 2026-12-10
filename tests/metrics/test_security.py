from fhe_dnn_bench.metrics.security import estimate, partial_check, table_check
from fhe_dnn_bench.params import CKKSParams, load_profile


def _params(log_n, bits, h=None):
    return CKKSParams(
        log_n=log_n, log_q=bits, log_p=[], log_scale=min(bits), secret_hamming_weight=h
    )


def test_he_standard_bound():
    ok = table_check(_params(13, [60, 60, 60, 38]))  # 218 bits
    assert ok.meets_target and not ok.flagged
    bad = table_check(_params(13, [60, 60, 60, 39]))  # 219 bits
    assert bad.meets_target is False and bad.flagged


def test_unverifiable_cases_are_flagged():
    assert table_check(_params(16, [60] * 10)).flagged  # N = 2^16 not in table
    assert table_check(_params(13, [40, 40], h=64)).flagged  # sparse secret


def test_estimate_falls_back_without_estimator():
    est = estimate(load_profile("P-small").params)
    assert est.method in ("he-standard-table", "lattice-estimator")
    assert est.meets_target


def test_partial_check():
    # Observed with ANT-ACE in auto mode: N = 128.
    tiny = partial_check(7, 210)
    assert tiny.meets_target is False and tiny.flagged
    assert partial_check(13, 230).meets_target is False  # lower bound already above 218
    unknown = partial_check(13, 200)
    assert unknown.meets_target is None and unknown.flagged
    assert partial_check(16, 600).method == "unverified"
