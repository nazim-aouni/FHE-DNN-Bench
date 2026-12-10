"""Timing metrics: compile gate, client-side phases and warm evaluation latency."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

MIN_TIMED_RUNS = 5
#: Target confidence of the distribution-free interval for the median latency.
CI_LEVEL = 0.95


def median_ci(samples: Sequence[float], level: float = CI_LEVEL) -> tuple[float, float, float]:
    """Distribution-free confidence interval for the median, from order statistics.

    Returns (low, high, coverage): [x_(k), x_(n-k+1)] with the largest k whose
    coverage 1 - 2·P(B <= k-1), B ~ Binomial(n, 1/2), is at least `level`. With
    fewer than 6 samples no interval reaches 95 %; the widest one, [min, max], is
    returned with its actual coverage (93.75 % for 5 runs, 75 % for 3).
    """
    xs = sorted(samples)
    n = len(xs)
    if n == 0:
        raise ValueError("no timing samples")

    def coverage(k: int) -> float:
        below = sum(math.comb(n, i) for i in range(k)) / 2**n
        return 1.0 - 2.0 * below

    k = 1
    while k + 1 <= (n + 1) // 2 and coverage(k + 1) >= level:
        k += 1
    return xs[k - 1], xs[n - k], coverage(k)


@dataclass(frozen=True)
class TimingSummary:
    median: float
    iqr: float
    q1: float
    q3: float
    min: float
    max: float
    runs: int
    ci_low: float
    ci_high: float
    ci_coverage: float

    def as_dict(self) -> dict[str, float | int]:
        keys = (
            "median",
            "iqr",
            "q1",
            "q3",
            "min",
            "max",
            "runs",
            "ci_low",
            "ci_high",
            "ci_coverage",
        )
        return {k: getattr(self, k) for k in keys}


def summarize(samples: Sequence[float], *, min_runs: int = MIN_TIMED_RUNS) -> TimingSummary:
    """Median and inter-quartile range over warm runs (warm-up already excluded)."""
    if len(samples) < 1:
        raise ValueError("no timing samples")
    if len(samples) < min_runs:
        raise ValueError(f"need at least {min_runs} timed runs, got {len(samples)}")
    arr = np.asarray(samples, dtype=np.float64)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    low, high, cov = median_ci(arr.tolist())
    return TimingSummary(
        median=float(med),
        iqr=float(q3 - q1),
        q1=float(q1),
        q3=float(q3),
        min=float(arr.min()),
        max=float(arr.max()),
        runs=len(arr),
        ci_low=float(low),
        ci_high=float(high),
        ci_coverage=float(cov),
    )


def enough_runs(
    done: int, elapsed_s: float, min_runs: int, max_runs: int, min_time_s: float
) -> bool:
    """Stopping rule for timed runs: at least `min_runs`, then more until the timed
    runs add up to `min_time_s` or `max_runs` is reached (cheap configurations get
    more samples, expensive ones the minimum)."""
    if done < min_runs:
        return False
    if done >= max_runs:
        return True
    mean = elapsed_s / done
    return elapsed_s + mean > min_time_s


def amortized(latency_s: float, samples_per_batch: int) -> float:
    """Per-sample time when a compiler packs several samples per ciphertext."""
    if samples_per_batch < 1:
        raise ValueError("samples_per_batch must be >= 1")
    return latency_s / samples_per_batch


@dataclass(frozen=True)
class CompileGate:
    """Compile time is a feasibility gate, not a ranking metric."""

    timeout_s: float | None  # None: no time limit
    max_mem_gib: float | None = None  # None: no memory limit (only a real OOM kill counts)

    def verdict(self, elapsed_s: float, peak_mem_gib: float | None = None) -> str:
        if self.timeout_s is not None and elapsed_s > self.timeout_s:
            return "timeout"
        limit = self.max_mem_gib
        if limit is not None and peak_mem_gib is not None and peak_mem_gib > limit:
            return "oom"
        return "ok"


class PhaseTimer:
    """Accumulates wall-clock time per named phase (keygen, encrypt, eval, decrypt...)."""

    def __init__(self) -> None:
        self.phases: dict[str, float] = {}

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.phases[name] = self.phases.get(name, 0.0) + time.perf_counter() - start
