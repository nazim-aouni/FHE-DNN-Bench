"""Fixed-model definitions of every non-linear operation, as polynomial arithmetic.

On the fixed-model track every compiler evaluates exactly these functions, so the
reference output is the same for all of them and precision measures FHE error only.
Each definition uses additions, multiplications and public constants, through an
`Ops` adapter, so that each emitter can express it in its own front end and the
NumPy reference follows the same arithmetic.

Definitions:
* square: x * x.
* relu: 0.5 * x * (1 + s(x / B)), where s = f o f o ... o f (`iterations` times) and
  f(t) = (35t - 35t^3 + 21t^5 - 5t^7) / 16 is the sign-approximating polynomial of
  Cheon et al. (ASIACRYPT 2020). B is the calibrated input bound.
* silu, sigmoid, gelu, tanh, poly: c_0 + c_1 u + ... + c_d u^d with u = x / B, where the
  coefficients interpolate the function on [-B, B] at Chebyshev points (poly: given).
* cheb (Orion's Chebyshev activations, e.g. SiLU of degree 127): sum c_k T_k(s x + t),
  the affine map taking Orion's fitted input range to [-1, 1].
* orion_relu (Orion's ReLU): x * S(x / P), S the composite minimax sign polynomial
  (degrees 15, 15, 27, Chebyshev basis, output in {0, 1}) and P Orion's integer postscale.
* softmax (rowwise): e = (1 + (x - c) / 2^r)^(2^r) approximates exp(x - c), where c bounds
  the scores from above and 2^r >= 16 (c - min score), so the base stays in [15/16, 1] even
  for masked scores; the row sum is inverted with Newton steps y <- y (2 - s y) from a
  calibrated start y0.
* layernorm / rmsnorm (rowwise): 1/sqrt(v + eps) by Newton steps y <- y (3 - v y^2) / 2
  from a calibrated start y0.
Bounds and starting points are calibrated on the benchmark inputs (`calibrate.py`) and
stored with the weights, so every compiler reads the same values.
"""

from __future__ import annotations

import math
from typing import Any, Protocol

import numpy as np

#: f_3 of Cheon et al., increasing degree.
SIGN_POLY = (0.0, 35 / 16, 0.0, -35 / 16, 0.0, 21 / 16, 0.0, -5 / 16)
DEFAULT_RELU_ITERATIONS = 4
DEFAULT_POLY_DEGREE = 15
NEWTON_ITERATIONS = 6


class Ops(Protocol):
    """Elementwise arithmetic an emitter provides (values are opaque handles)."""

    def mul(self, a: Any, b: Any) -> Any: ...

    def mul_const(self, a: Any, c: float) -> Any: ...

    def add(self, a: Any, b: Any) -> Any: ...

    def add_const(self, a: Any, c: float) -> Any: ...


class NumpyOps:
    def mul(self, a, b):
        return a * b

    def mul_const(self, a, c):
        return a * c

    def add(self, a, b):
        return a + b

    def add_const(self, a, c):
        return a + c


# -- functions -------------------------------------------------------------------


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


FUNCTIONS = {
    "silu": lambda x: x / (1.0 + np.exp(-x)),
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "gelu": _gelu,
    "tanh": np.tanh,
}


def fit_coefficients(kind: str, bound: float, degree: int) -> np.ndarray:
    """Monomial coefficients (increasing degree) of the interpolant of kind(B u) on [-1, 1]."""
    fn = FUNCTIONS[kind]
    cheb = np.polynomial.chebyshev.chebinterpolate(lambda u: fn(bound * u), degree)
    coeffs = np.polynomial.chebyshev.cheb2poly(cheb)
    coeffs = np.pad(coeffs, (0, degree + 1 - len(coeffs)))
    # Exact zeros for (anti)symmetric functions keep the evaluation cheaper and identical.
    coeffs[np.abs(coeffs) < 1e-12 * np.max(np.abs(coeffs))] = 0.0
    return coeffs


def bound_for(max_abs: float) -> float:
    """Power of two covering max_abs with a 5 % margin, at least 1 (stable under tiny drift)."""
    return float(2.0 ** math.ceil(math.log2(max(max_abs * 1.05, 1.0))))


#: 2^r >= EXP_FACTOR * span keeps (1 + t / 2^r)^(2^r) within a few percent of exp(t)
#: where the softmax weights are not negligible.
EXP_FACTOR = 16


def exp_exponent(span: float) -> int:
    """r with 2^r >= EXP_FACTOR * span, where span bounds c - x over the scores."""
    return max(1, math.ceil(math.log2(EXP_FACTOR * span)))


# -- evaluation ------------------------------------------------------------------


def poly_eval(u: Any, coeffs: np.ndarray | list[float], ops: Ops) -> Any:
    """sum c_i u^i with powers by repeated squaring (multiplicative depth ceil(log2 d))."""
    coeffs = [float(c) for c in coeffs]
    degree = max((i for i, c in enumerate(coeffs) if c != 0.0), default=0)
    powers: dict[int, Any] = {1: u}

    def power(i: int) -> Any:
        if i not in powers:
            high = 1 << (i.bit_length() - 1)
            if high == i:
                half = power(i // 2)
                powers[i] = ops.mul(half, half)
            else:
                powers[i] = ops.mul(power(high), power(i - high))
        return powers[i]

    acc = None
    for i in range(1, degree + 1):
        if coeffs[i] == 0.0:
            continue
        term = ops.mul_const(power(i), coeffs[i])
        acc = term if acc is None else ops.add(acc, term)
    if acc is None:
        raise ValueError("constant polynomial")
    return ops.add_const(acc, coeffs[0]) if coeffs[0] != 0.0 else acc


def cheb_eval(u: Any, coeffs: np.ndarray | list[float], ops: Ops) -> Any:
    """sum c_k T_k(u) for u in [-1, 1], with T_k built by the doubling recurrences.

    T_2k = 2 T_k^2 - 1 and T_2k+1 = 2 T_k+1 T_k - u (multiplicative depth ceil(log2 d));
    the factor 2 is an addition (t + t), which costs no level in CKKS.
    """
    coeffs = [float(c) for c in coeffs]
    degree = max((i for i, c in enumerate(coeffs) if c != 0.0), default=0)
    t: dict[int, Any] = {1: u}

    def cheb_t(k: int) -> Any:
        if k not in t:
            if k % 2 == 0:
                h = cheb_t(k // 2)
                t[k] = ops.add_const(ops.mul(h, ops.add(h, h)), -1.0)
            else:
                a, b = cheb_t((k + 1) // 2), cheb_t((k - 1) // 2)
                t[k] = ops.add(ops.mul(a, ops.add(b, b)), ops.mul_const(u, -1.0))
        return t[k]

    acc = None
    for k in range(1, degree + 1):
        if coeffs[k] == 0.0:
            continue
        term = ops.mul_const(cheb_t(k), coeffs[k])
        acc = term if acc is None else ops.add(acc, term)
    if acc is None:
        raise ValueError("constant polynomial")
    return ops.add_const(acc, coeffs[0]) if coeffs[0] != 0.0 else acc


def pack_cheb(scale: float, shift: float, coeffs) -> np.ndarray:
    """Coefficients parameter of a "cheb" activation: f(x) = sum c_k T_k(scale x + shift)."""
    return np.asarray([scale, shift, *coeffs], dtype=np.float64)


def pack_orion_relu(inv_postscale: float, sign_polys) -> np.ndarray:
    """Coefficients parameter of an "orion_relu": x * S(x / postscale), S = p_n o ... o p_1."""
    degrees = [len(c) - 1 for c in sign_polys]
    flat = [c for poly in sign_polys for c in poly]
    return np.asarray([inv_postscale, len(degrees), *degrees, *flat], dtype=np.float64)


def unpack_orion_relu(packed) -> tuple[float, list[np.ndarray]]:
    packed = np.asarray(packed, dtype=np.float64)
    n = int(packed[1])
    degrees = [int(d) for d in packed[2 : 2 + n]]
    polys, pos = [], 2 + n
    for d in degrees:
        polys.append(packed[pos : pos + d + 1])
        pos += d + 1
    return float(packed[0]), polys


def activation(
    kind: str, x: Any, ops: Ops, *, bound: float = 1.0, coeffs=None, iterations: int = 0
):
    """Evaluate one fixed-model activation."""
    if kind == "square":
        return ops.mul(x, x)
    if kind == "cheb":
        c = np.asarray(coeffs, dtype=np.float64)
        scale, shift = float(c[0]), float(c[1])
        u = x if scale == 1.0 else ops.mul_const(x, scale)
        if shift != 0.0:
            u = ops.add_const(u, shift)
        return cheb_eval(u, c[2:], ops)
    if kind == "orion_relu":
        inv_post, polys = unpack_orion_relu(coeffs)
        s = x if inv_post == 1.0 else ops.mul_const(x, inv_post)
        for poly in polys:
            s = cheb_eval(s, poly, ops)
        return ops.mul(x, s)
    if kind == "relu":
        s = ops.mul_const(x, 1.0 / bound)
        for _ in range(iterations or DEFAULT_RELU_ITERATIONS):
            s = poly_eval(s, SIGN_POLY, ops)
        # 0.5 x (1 + s) = 0.5 x + 0.5 x s
        half_x = ops.mul_const(x, 0.5)
        return ops.add(half_x, ops.mul(half_x, s))
    if coeffs is None:
        raise ValueError(f"{kind}: coefficients required")
    return poly_eval(ops.mul_const(x, 1.0 / bound), coeffs, ops)


def exp_shifted(x: Any, shift: float, r: int, ops: Ops) -> Any:
    """(1 + (x - c) / 2^r)^(2^r), an approximation of exp(x - c)."""
    t = ops.add_const(ops.mul_const(x, 1.0 / 2**r), 1.0 - shift / 2**r)
    for _ in range(r):
        t = ops.mul(t, t)
    return t


def newton_inverse(s: Any, y0: float, ops: Ops, iterations: int = NEWTON_ITERATIONS) -> Any:
    """y <- y (2 - s y), starting from the public constant y0."""
    y = None
    for _ in range(iterations):
        sy = ops.mul_const(s, y0) if y is None else ops.mul(s, y)
        corr = ops.add_const(ops.mul_const(sy, -1.0), 2.0)
        y = ops.mul_const(corr, y0) if y is None else ops.mul(y, corr)
    return y


def newton_inv_sqrt(v: Any, y0: float, ops: Ops, iterations: int = NEWTON_ITERATIONS) -> Any:
    """y <- y (3 - v y^2) / 2, starting from the public constant y0."""
    y = None
    for _ in range(iterations):
        y2v = ops.mul_const(v, y0 * y0) if y is None else ops.mul(v, ops.mul(y, y))
        corr = ops.add_const(ops.mul_const(y2v, -0.5), 1.5)
        y = ops.mul_const(corr, y0) if y is None else ops.mul(y, corr)
    return y


def newton_start(low: float, high: float, inverse_sqrt: bool) -> float:
    """Constant start for Newton's method that converges on [low, high] (low > 0)."""
    if inverse_sqrt:
        # Converges for y0 in (0, sqrt(3 / high)); pick the geometric middle of the range.
        return float(min(1.0 / math.sqrt(math.sqrt(low * high)), 0.9 * math.sqrt(3.0 / high)))
    return float(2.0 / (low + high))


def newton_iterations(
    low: float, high: float, y0: float, inverse_sqrt: bool, tol: float = 1e-6, cap: int = 16
) -> int:
    """Fewest Newton steps reaching relative error tol over [low, high] from y0."""
    v = np.geomspace(max(low, 1e-12), max(high, low * (1 + 1e-9), 1e-12), 257)
    exact = 1.0 / np.sqrt(v) if inverse_sqrt else 1.0 / v
    step = newton_inv_sqrt if inverse_sqrt else newton_inverse
    for k in range(1, cap + 1):
        if np.max(np.abs(step(v, y0, NumpyOps(), k) / exact - 1.0)) < tol:
            return k
    return cap
