"""Vector-program building blocks for EVA (which has no tensor operators).

Dense layers use the diagonal method (Halevi-Shoup): for an n x n matrix W,
W x = sum_i diag_i(W) * rotate_left(x, i), with diag_i(W)[j] = W[j][(j + i) mod n].
Matrices are zero-padded to the vector size.
"""

from __future__ import annotations

import numpy as np


def padded(matrix: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, n))
    rows, cols = matrix.shape
    out[:rows, :cols] = matrix
    return out


def diagonals(matrix: np.ndarray) -> list[list[float]]:
    n = matrix.shape[0]
    return [[float(matrix[j][(j + i) % n]) for j in range(n)] for i in range(n)]


def matvec(x, matrix: np.ndarray, n: int):
    """EVA expression for (padded matrix) @ x, skipping all-zero diagonals."""
    acc = None
    for i, diag in enumerate(diagonals(padded(matrix, n))):
        if not any(diag):
            continue
        term = (x << i if i else x) * diag
        acc = term if acc is None else acc + term
    return acc


def vector(values: np.ndarray, n: int) -> list[float]:
    out = [0.0] * n
    out[: len(values)] = [float(v) for v in values]
    return out
