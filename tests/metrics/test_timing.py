import pytest

from fhe_dnn_bench.metrics.timing import (
    CompileGate,
    PhaseTimer,
    amortized,
    enough_runs,
    median_ci,
    summarize,
)


def test_summarize_median_and_iqr():
    s = summarize([1.0, 2.0, 3.0, 4.0, 5.0])
    assert s.median == 3.0
    assert s.q1 == 2.0 and s.q3 == 4.0
    assert s.iqr == 2.0
    assert s.runs == 5


def test_summarize_requires_minimum_runs():
    with pytest.raises(ValueError):
        summarize([1.0, 2.0])
    assert summarize([1.0, 2.0], min_runs=2).median == 1.5


def test_amortized():
    assert amortized(10.0, 4) == 2.5
    with pytest.raises(ValueError):
        amortized(1.0, 0)


def test_compile_gate():
    gate = CompileGate(timeout_s=10, max_mem_gib=1)
    assert gate.verdict(5) == "ok"
    assert gate.verdict(11) == "timeout"
    assert gate.verdict(5, peak_mem_gib=2) == "oom"


def test_phase_timer_accumulates():
    timer = PhaseTimer()
    for _ in range(2):
        with timer.phase("eval_s"):
            pass
    assert set(timer.phases) == {"eval_s"}
    assert timer.phases["eval_s"] >= 0


def test_median_ci_order_statistics():
    assert median_ci([5, 1, 4, 2, 3]) == (1, 5, pytest.approx(1 - 2 / 32))  # 93.75 %
    lo, hi, cov = median_ci(list(range(1, 11)))  # n = 10: [x(2), x(9)], 97.9 %
    assert (lo, hi) == (2, 9) and cov == pytest.approx(1 - 2 * 11 / 1024)
    lo, hi, cov = median_ci(list(range(1, 31)))  # n = 30: [x(10), x(21)], >= 95 %
    assert (lo, hi) == (10, 21) and cov >= 0.95


def test_stopping_rule():
    assert not enough_runs(4, 0.4, 5, 30, 60)  # below the minimum
    assert not enough_runs(5, 0.5, 5, 30, 60)  # cheap: keep going
    assert enough_runs(30, 3.0, 5, 30, 60)  # cap
    assert enough_runs(5, 500.0, 5, 30, 60)  # expensive: the minimum is enough
    assert enough_runs(5, 0.5, 5, 5, 0.0)  # fixed count


def test_compile_gate_without_limits():
    assert CompileGate(None).verdict(10**7, 900.0) == "ok"
    assert CompileGate(10.0, max_mem_gib=64).verdict(5.0, 65.0) == "oom"
