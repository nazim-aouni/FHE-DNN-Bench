"""Evaluation-key metrics: rotation-key count (compiler-intrinsic) and key memory."""

from __future__ import annotations

from dataclasses import dataclass

from fhe_dnn_bench.metrics.memory import WORD_BYTES, to_mib
from fhe_dnn_bench.params import CKKSParams


def switching_key_bytes(log_n: int, dnum: int, num_primes_qp: int) -> int:
    """One hybrid key-switching key ≈ 2 · dnum · N · (#primes in QP) · 8 B."""
    return 2 * dnum * (1 << log_n) * num_primes_qp * WORD_BYTES


@dataclass(frozen=True)
class KeyInventory:
    relin: int = 1
    rotation: int = 0
    bootstrapping: int = 0
    conjugation: int = 0

    @property
    def total(self) -> int:
        return self.relin + self.rotation + self.bootstrapping + self.conjugation


def key_memory_mib(inventory: KeyInventory, params: CKKSParams) -> float:
    """Estimated eval-key memory (relin + rotation + bootstrapping) in MiB."""
    per_key = switching_key_bytes(params.log_n, params.dnum, params.num_primes_qp)
    return to_mib(per_key * inventory.total)


def distinct_rotations(steps: list[int], slots: int) -> int:
    """Number of distinct non-trivial Galois rotations among `steps` (mod slots)."""
    return len({s % slots for s in steps} - {0})
