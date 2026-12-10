"""Security estimation for the parameters a run actually used.

Primary method: the lattice-estimator (https://github.com/malb/lattice-estimator),
which needs SageMath and therefore runs in its own container (docker/security).
Fallback: the HomomorphicEncryption.org Standard (2018) bound for uniform
ternary secrets at 128-bit classical security. Anything neither method covers is
reported as unverified, never assumed secure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from fhe_dnn_bench.params import CKKSParams

TARGET_BITS = 128
ERROR_STDDEV = 3.19

#: Max log2(QP) for 128-bit classical security, uniform ternary secret
#: (HE Standard 2018, Table 1). N = 2^16 is not covered by the table.
HE_STANDARD_128_MAX_LOGQP = {10: 27, 11: 54, 12: 109, 13: 218, 14: 438, 15: 881}

Method = Literal["lattice-estimator", "he-standard-table", "unverified"]


@dataclass(frozen=True)
class SecurityEstimate:
    bits: float | None
    method: Method
    meets_target: bool | None
    note: str = ""

    @property
    def flagged(self) -> bool:
        """True when the run must be flagged: insecure or not verifiable."""
        return self.meets_target is not True

    @property
    def verdict(self) -> str:
        if self.meets_target is None:
            return "unverified"
        return "secure" if self.meets_target else "insecure"


def _lattice_estimator(params: CKKSParams) -> SecurityEstimate:
    from estimator import LWE, ND  # type: ignore[import-not-found]  # Sage-only dependency

    n = params.n
    q = 2**params.log_qp
    h = params.secret_hamming_weight
    if h is None:
        secret = ND.UniformMod(3)
    else:
        try:
            secret = ND.SparseTernary(n=n, p=h // 2, m=h - h // 2)
        except TypeError:  # older estimator signature
            secret = ND.SparseTernary(n, h // 2, h - h // 2)
    lwe = LWE.Parameters(n=n, q=q, Xs=secret, Xe=ND.DiscreteGaussian(ERROR_STDDEV))
    costs = LWE.estimate.rough(lwe)
    rop = min(float(c["rop"]) for c in costs.values())
    bits = math.log2(rop)
    return SecurityEstimate(bits=bits, method="lattice-estimator", meets_target=bits >= TARGET_BITS)


def table_check(params: CKKSParams) -> SecurityEstimate:
    if params.secret_hamming_weight is not None:
        return SecurityEstimate(
            None,
            "unverified",
            None,
            "fixed-weight secret: HE Standard table assumes uniform ternary",
        )
    bound = HE_STANDARD_128_MAX_LOGQP.get(params.log_n)
    if bound is None:
        return SecurityEstimate(
            None, "unverified", None, f"logN={params.log_n} not in HE Standard table"
        )
    ok = params.log_qp <= bound
    note = f"logQP={params.log_qp}, bound={bound}"
    return SecurityEstimate(TARGET_BITS if ok else None, "he-standard-table", ok, note)


def partial_check(log_n: int, min_log_q: int | None) -> SecurityEstimate:
    """Verdict when only N and a lower bound on log Q are known (no full chain).

    A sparse secret is never more secure than a uniform ternary one, so
    exceeding the uniform-ternary bound proves insecurity for any secret.
    """
    if log_n < min(HE_STANDARD_128_MAX_LOGQP):
        return SecurityEstimate(None, "he-standard-table", False, f"N = 2^{log_n} is below 2^10")
    bound = HE_STANDARD_128_MAX_LOGQP.get(log_n)
    if bound is not None and min_log_q is not None and min_log_q > bound:
        note = f"log Q >= {min_log_q} > bound {bound} for N = 2^{log_n}"
        return SecurityEstimate(None, "he-standard-table", False, note)
    return SecurityEstimate(
        None, "unverified", None, "compiler does not expose the full modulus chain"
    )


def estimate(params: CKKSParams, *, use_estimator: bool = True) -> SecurityEstimate:
    """Estimate security; prefer the lattice-estimator when importable."""
    if use_estimator:
        try:
            return _lattice_estimator(params)
        except ImportError:
            pass
        except Exception as exc:  # estimator API drift must not crash a benchmark run
            fallback = table_check(params)
            return SecurityEstimate(
                fallback.bits, fallback.method, fallback.meets_target, f"estimator failed: {exc}"
            )
    return table_check(params)
