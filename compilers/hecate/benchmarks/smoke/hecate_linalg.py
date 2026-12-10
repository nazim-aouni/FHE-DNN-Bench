"""Vector-program building blocks for the Hecate frontend (no tensor operators).

Values occupy every slot of the ciphertext: a length-n vector is tiled across all
SLOTS slots, so cyclic rotations by fewer than n steps stay within each tile.
Dense layers use the diagonal method (Halevi-Shoup): W x = sum_i diag_i(W) * rot(x, i),
with diag_i(W)[j] = W[j][(j + i) mod n]. Matrices are zero-padded to n x n.
"""

from __future__ import annotations

import numpy as np

#: Slot count of the SEAL HEVM runtime (N = 2^15).
SLOTS = 1 << 14


def tile(values: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad `values` to length n and repeat it across all slots."""
    padded = np.zeros(n)
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    padded[: flat.size] = flat
    return np.tile(padded, SLOTS // n)


def plain(values: np.ndarray, n: int):
    import hecate as hc

    return hc.Plain(tile(values, n).tolist())


def matvec(x, matrix: np.ndarray, n: int):
    """Hecate expression for (padded matrix) @ x, skipping all-zero diagonals."""
    padded = np.zeros((n, n))
    rows, cols = matrix.shape
    padded[:rows, :cols] = matrix
    acc = None
    for i in range(n):
        diag = np.array([padded[j][(j + i) % n] for j in range(n)])
        if not diag.any():
            continue
        term = (x.rotate(i) if i else x) * plain(diag, n)
        acc = term if acc is None else acc + term
    return acc
