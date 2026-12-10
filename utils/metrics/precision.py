"""Output-quality metrics for approximate (CKKS) inference."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: Reported precision is capped: an exact match is not "infinite" precision.
PRECISION_CAP_BITS = 60.0


def _as_pair(y_fhe: np.ndarray, y_plain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(y_fhe, dtype=np.float64), np.asarray(y_plain, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: fhe {a.shape} vs plain {b.shape}")
    return a, b


def max_abs_error(y_fhe: np.ndarray, y_plain: np.ndarray) -> float:
    a, b = _as_pair(y_fhe, y_plain)
    return float(np.max(np.abs(a - b)))


def mean_abs_error(y_fhe: np.ndarray, y_plain: np.ndarray) -> float:
    a, b = _as_pair(y_fhe, y_plain)
    return float(np.mean(np.abs(a - b)))


def precision_bits(y_fhe: np.ndarray, y_plain: np.ndarray) -> float:
    """−log2 ‖y_fhe − y_plain‖∞, capped at PRECISION_CAP_BITS."""
    err = max_abs_error(y_fhe, y_plain)
    if not math.isfinite(err):
        return 0.0 if math.isinf(err) else float("nan")
    if err == 0.0:
        return PRECISION_CAP_BITS
    return min(-math.log2(err), PRECISION_CAP_BITS)


def rel_precision_bits(y_fhe: np.ndarray, y_plain: np.ndarray) -> float:
    """−log2(‖y_fhe − y_plain‖∞ / ‖y_plain‖∞): precision relative to the output scale."""
    a, b = _as_pair(y_fhe, y_plain)
    scale = float(np.max(np.abs(b)))
    err = max_abs_error(a, b)
    if not math.isfinite(err):
        return 0.0 if math.isinf(err) else float("nan")
    if err == 0.0:
        return PRECISION_CAP_BITS
    if scale == 0.0:
        return 0.0
    return min(-math.log2(err / scale), PRECISION_CAP_BITS)


def argmax_agreement(logits_fhe: np.ndarray, logits_plain: np.ndarray) -> float:
    """Fraction of samples whose predicted class is unchanged by encryption."""
    a, b = _as_pair(logits_fhe, logits_plain)
    return float(np.mean(np.argmax(a, axis=-1) == np.argmax(b, axis=-1)))


def accuracy_delta_pp(
    logits_fhe: np.ndarray, logits_plain: np.ndarray, labels: np.ndarray
) -> float:
    """Top-1 accuracy (FHE) − top-1 accuracy (plaintext), in percentage points."""
    a, b = _as_pair(logits_fhe, logits_plain)
    labels = np.asarray(labels)
    acc_fhe = np.mean(np.argmax(a, axis=-1) == labels)
    acc_plain = np.mean(np.argmax(b, axis=-1) == labels)
    return float(100.0 * (acc_fhe - acc_plain))


@dataclass(frozen=True)
class PrecisionReport:
    precision_bits: float
    rel_precision_bits: float
    max_abs_error: float
    mean_abs_error: float
    argmax_agreement: float | None

    @classmethod
    def compute(cls, y_fhe: np.ndarray, y_plain: np.ndarray) -> PrecisionReport:
        a, b = _as_pair(y_fhe, y_plain)
        agreement = argmax_agreement(a, b) if a.ndim >= 2 and a.shape[-1] > 1 else None
        return cls(
            precision_bits=precision_bits(a, b),
            rel_precision_bits=rel_precision_bits(a, b),
            max_abs_error=max_abs_error(a, b),
            mean_abs_error=mean_abs_error(a, b),
            argmax_agreement=agreement,
        )
