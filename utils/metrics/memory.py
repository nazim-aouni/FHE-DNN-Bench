"""Memory metrics: peak RAM, plaintext-weight footprint and ciphertext sizes."""

from __future__ import annotations

import re
from pathlib import Path

MIB = 1 << 20
WORD_BYTES = 8  # one RNS residue coefficient stored as uint64

_TIME_V_RSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def parse_time_v(stderr: str) -> float | None:
    """Peak RSS in MiB from `/usr/bin/time -v` output."""
    match = _TIME_V_RSS.search(stderr)
    return int(match.group(1)) / 1024 if match else None


def read_cgroup_peak(cgroup_dir: Path = Path("/sys/fs/cgroup")) -> float | None:
    """Peak memory in MiB from cgroup v2 `memory.peak` (Linux >= 5.19)."""
    path = cgroup_dir / "memory.peak"
    try:
        return int(path.read_text().strip()) / MIB
    except (OSError, ValueError):
        return None


def poly_bytes(log_n: int, num_primes: int) -> int:
    return (1 << log_n) * num_primes * WORD_BYTES


def ciphertext_bytes(log_n: int, num_primes: int, degree: int = 1) -> int:
    """Size of a ciphertext with `degree + 1` polynomials at a level with `num_primes` primes."""
    return (degree + 1) * poly_bytes(log_n, num_primes)


def plaintext_weights_bytes(num_plaintexts: int, log_n: int, num_primes: int) -> int:
    """Footprint of pre-encoded plaintexts (e.g. diagonals), often larger than the keys."""
    return num_plaintexts * poly_bytes(log_n, num_primes)


def to_mib(n_bytes: float) -> float:
    return n_bytes / MIB
