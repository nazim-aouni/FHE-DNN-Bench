"""Helpers to emit linalg-on-tensors MLIR with weights baked in as constants."""

from __future__ import annotations

import numpy as np


def dense_literal(array: np.ndarray) -> str:
    """MLIR dense<...> literal with float32-exact values."""
    arr = np.asarray(array, dtype=np.float32)

    def fmt(a: np.ndarray) -> str:
        if a.ndim == 0:
            return f"{float(a):.9e}"
        return "[" + ", ".join(fmt(x) for x in a) + "]"

    return f"dense<{fmt(arr)}>"


def tensor_type(shape: tuple[int, ...]) -> str:
    return "tensor<" + "x".join(map(str, shape)) + "xf32>"


class Builder:
    """Minimal SSA builder for the few ops the smoke benchmarks need.

    Uses 1-D tensors and linalg.matvec, following tests/Examples/common/matvec_512x784.mlir.
    """

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._n = 0

    def _fresh(self, prefix: str = "v") -> str:
        self._n += 1
        return f"%{prefix}{self._n}"

    def constant(self, array: np.ndarray) -> str:
        name = self._fresh("c")
        self.lines.append(
            f"{name} = arith.constant {dense_literal(array)} : {tensor_type(np.shape(array))}"
        )
        return name

    def matvec(self, matrix: str, x: str, init: str, rows: int, cols: int) -> str:
        """rows x cols matrix times a length-cols vector, accumulated into `init`."""
        res = self._fresh("mv")
        self.lines.append(
            f"{res} = linalg.matvec ins({matrix}, {x} : {tensor_type((rows, cols))}, {tensor_type((cols,))})"
            f" outs({init} : {tensor_type((rows,))}) -> {tensor_type((rows,))}"
        )
        return res

    def square(self, x: str, size: int) -> str:
        res = self._fresh("sq")
        self.lines.append(f"{res} = arith.mulf {x}, {x} : {tensor_type((size,))}")
        return res

    def dense(self, x: str, weight: np.ndarray, bias: np.ndarray | None) -> str:
        """W x + b as a matvec accumulating into the bias (layout of matvec_512x784.mlir)."""
        rows, cols = np.shape(weight)
        w = self.constant(np.asarray(weight))
        b = self.constant(np.zeros(rows) if bias is None else np.asarray(bias))
        return self.matvec(w, x, b, rows, cols)

    def function(self, name: str, arg_shape: tuple[int, ...], result: str, result_type: str) -> str:
        body = "\n".join(f"    {line}" for line in self.lines)
        return (
            f"func.func @{name}(%x: {tensor_type(arg_shape)} {{secret.secret}}) -> {result_type} {{\n"
            f"{body}\n    return {result} : {result_type}\n}}\n"
        )
