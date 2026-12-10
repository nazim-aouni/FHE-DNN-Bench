"""CKKS parameter profiles and helpers.

A *profile* (configs/params/<name>.yaml) is the shared, fixed parameter set used
in `fixed` mode. `CKKSParams` is what a compiler actually ran with, recorded for
every run in both modes.
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fhe_dnn_bench import REPO_ROOT

PARAMS_DIR = REPO_ROOT / "configs" / "params"


class BootstrapParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    log_p: list[int] = Field(
        default_factory=list, description="Extra P primes used by bootstrapping keys"
    )
    library_default: bool = True


class CKKSParams(BaseModel):
    """Concrete CKKS parameters (requested profile or compiler-chosen)."""

    model_config = ConfigDict(extra="forbid")

    log_n: int = Field(ge=10, le=17)
    log_q: list[int] = Field(min_length=1, description="Bit sizes of the Q chain, q0 first")
    log_p: list[int] = Field(
        default_factory=list, description="Bit sizes of the key-switching P primes"
    )
    log_scale: int = Field(ge=10, le=80)
    secret_hamming_weight: int | None = Field(
        default=None, description="Fixed-weight sparse secret; None means uniform ternary"
    )
    ring_type: str = "standard"
    bootstrapping: BootstrapParams | None = None

    @model_validator(mode="after")
    def _check_scale(self) -> CKKSParams:
        if self.log_scale > max(self.log_q):
            raise ValueError("log_scale cannot exceed the largest Q prime")
        return self

    @property
    def n(self) -> int:
        return 1 << self.log_n

    @property
    def slots(self) -> int:
        return self.n // 2 if self.ring_type == "standard" else self.n

    @property
    def levels(self) -> int:
        """Multiplicative levels available before bootstrapping (L = |Q| - 1)."""
        return len(self.log_q) - 1

    @property
    def log_qp(self) -> int:
        return sum(self.log_q) + sum(self.log_p)

    @property
    def num_primes_qp(self) -> int:
        return len(self.log_q) + len(self.log_p)

    @property
    def dnum(self) -> int:
        """Gadget decomposition number for hybrid key switching."""
        if not self.log_p:
            return len(self.log_q)
        return math.ceil(len(self.log_q) / len(self.log_p))


class ParamProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    use: str
    source: str
    params: CKKSParams


def list_profiles(directory: Path = PARAMS_DIR) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.yaml"))


def load_profile(name: str, directory: Path = PARAMS_DIR) -> ParamProfile:
    path = directory / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"unknown parameter profile '{name}' (looked in {directory})")
    with path.open() as fh:
        return ParamProfile.model_validate(yaml.safe_load(fh))


# --- NTT-friendly prime generation (needed by drivers that take explicit moduli) ---

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_probable_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24, which covers 64-bit moduli."""
    if n < 2:
        return False
    for p in _MR_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def ntt_primes(bits: int, log_n: int, count: int, exclude: set[int] | None = None) -> list[int]:
    """Return `count` distinct primes q ≡ 1 (mod 2N) just below 2^bits.

    Searching only downwards keeps every prime at exactly `bits` bits, so the
    modulus chain never exceeds the profile's log QP (and its security bound).
    """
    if count <= 0:
        return []
    m = 2 << log_n
    exclude = set(exclude or ())
    found: list[int] = []
    candidate = (1 << bits) + 1 - m
    floor = 1 << (bits - 1)
    while len(found) < count:
        if candidate <= floor:
            raise ValueError(f"not enough NTT-friendly {bits}-bit primes for logN={log_n}")
        if candidate not in exclude and is_probable_prime(candidate):
            found.append(candidate)
            exclude.add(candidate)
        candidate -= m
    return found


def materialize_moduli(params: CKKSParams) -> tuple[list[int], list[int]]:
    """Turn bit sizes into concrete (Q, P) prime lists without duplicates."""
    used: set[int] = set()

    def take(bits: int) -> int:
        (prime,) = ntt_primes(bits, params.log_n, 1, used)
        used.add(prime)
        return prime

    q = [take(bits) for bits in params.log_q]
    p = [take(bits) for bits in params.log_p]
    return q, p
