"""Shared model graph -> single-ciphertext vector program (for EVA and Hecate).

Vector-level compilers have no tensor operators, so every value is one vector of n slots
(n a power of two): the value flattened in row-major order, zero-padded. Every linear
operation (convolution, dense layer, pooling, slicing, concatenation, permutation,
transposition, row sums) is a sparse n x n matrix applied with the diagonal method in
baby-step giant-step form; elementwise operations map directly. An encrypted x encrypted
matrix product A (m x k) B (k x n) expands both operands to m*k*n slots with linear maps,
multiplies them and sums over k with a third linear map.

This is a generic layout, not a hand-optimized packing: it measures what the compiler does
with a straightforward vector program. Values larger than the slot count are refused.

Backends implement `VectorOps`; `NumpyVectorOps` evaluates the same program in plaintext
(used to check the lowering against the reference).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from fhe_dnn_bench.models import activations as acts
from fhe_dnn_bench.models import transforms
from fhe_dnn_bench.models.ir import POLY_ACTS, Graph, Node
from fhe_dnn_bench.models.reference import mask_matrix, rope_tables
from fhe_dnn_bench.status import UnsupportedError

#: Cap on nonzeros of one linear map (keeps program construction tractable).
MAX_NNZ = 1 << 24


class VectorOps(Protocol):
    def rotate(self, x: Any, k: int) -> Any: ...  # left rotation by k slots

    def mul(self, x: Any, y: Any) -> Any: ...

    def mul_plain(self, x: Any, v: np.ndarray) -> Any: ...

    def add(self, x: Any, y: Any) -> Any: ...

    def add_plain(self, x: Any, v: np.ndarray) -> Any: ...

    def mul_scalar(self, x: Any, c: float) -> Any: ...

    def add_scalar(self, x: Any, c: float) -> Any: ...


class NumpyVectorOps:
    """Plaintext evaluation of a vector program, tracking multiplicative depth."""

    def rotate(self, x, k):
        return (np.roll(x[0], -k), x[1])

    def mul(self, x, y):
        return (x[0] * y[0], max(x[1], y[1]) + 1)

    def mul_plain(self, x, v):
        return (x[0] * v, x[1] + 1)

    def add(self, x, y):
        return (x[0] + y[0], max(x[1], y[1]))

    def add_plain(self, x, v):
        return (x[0] + v, x[1])

    def mul_scalar(self, x, c):
        return (x[0] * c, x[1] + 1)

    def add_scalar(self, x, c):
        return (x[0] + c, x[1])


@dataclass
class Sparse:
    """COO matrix (out_size x in_size)."""

    rows: np.ndarray
    cols: np.ndarray
    vals: np.ndarray
    out_size: int
    in_size: int


def _sparse(rows, cols, vals, out_size, in_size) -> Sparse:
    rows, cols, vals = (np.asarray(v).reshape(-1) for v in (rows, cols, vals))
    keep = vals != 0
    if keep.sum() > MAX_NNZ:
        raise UnsupportedError(f"vector lowering: a linear map has {int(keep.sum()):,} nonzeros")
    return Sparse(
        rows[keep].astype(np.int64),
        cols[keep].astype(np.int64),
        vals[keep].astype(np.float64),
        out_size,
        in_size,
    )


def conv_matrix(w: np.ndarray, in_shape, stride: int, padding: int, groups: int) -> Sparse:
    cout, cg, k, _ = w.shape
    cin, h, wd = in_shape
    ho = (h + 2 * padding - k) // stride + 1
    wo = (wd + 2 * padding - k) // stride + 1
    co, ci, oy, ox = np.meshgrid(
        np.arange(cout), np.arange(cg), np.arange(ho), np.arange(wo), indexing="ij"
    )
    cin_abs = (co // (cout // groups)) * cg + ci
    out_rows = co * ho * wo + oy * wo + ox
    rows, cols, vals = [], [], []
    total = 0
    for ky in range(k):  # one kernel tap at a time keeps memory proportional to nnz
        for kx in range(k):
            iy = oy * stride + ky - padding
            ix = ox * stride + kx - padding
            valid = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < wd)
            v = np.broadcast_to(w[:, :, ky, kx][:, :, None, None], valid.shape)[valid]
            keep = v != 0
            total += int(keep.sum())
            if total > MAX_NNZ:
                raise UnsupportedError(
                    f"vector lowering: a convolution has over {MAX_NNZ:,} nonzeros"
                )
            rows.append(out_rows[valid][keep])
            cols.append((cin_abs * h * wd + iy * wd + ix)[valid][keep])
            vals.append(v[keep])
    return Sparse(
        np.concatenate(rows).astype(np.int64),
        np.concatenate(cols).astype(np.int64),
        np.concatenate(vals).astype(np.float64),
        cout * ho * wo,
        cin * h * wd,
    )


def dense_matrix(w: np.ndarray) -> Sparse:
    r, c = np.nonzero(w)
    return _sparse(r, c, w[r, c], w.shape[0], w.shape[1])


def selection(out_from_in: np.ndarray, in_size: int, scale=1.0) -> Sparse:
    """out[i] = scale * in[out_from_in[i]] (scale may be a vector)."""
    out = np.arange(len(out_from_in))
    vals = np.broadcast_to(np.asarray(scale, dtype=np.float64), out.shape)
    return _sparse(out, np.asarray(out_from_in), vals, len(out_from_in), in_size)


def _flat_index(shape) -> np.ndarray:
    return np.arange(int(np.prod(shape))).reshape(shape)


def _diagonals(m: Sparse, n: int) -> dict[int, np.ndarray]:
    """D_d[r] = M[r, (r + d) mod n] for every nonzero diagonal d."""
    d = (m.cols - m.rows) % n
    out: dict[int, np.ndarray] = {}
    order = np.argsort(d, kind="stable")
    d_sorted = d[order]
    splits = np.flatnonzero(np.diff(d_sorted)) + 1
    for idx in np.split(order, splits):
        if len(idx) == 0:
            continue
        vec = np.zeros(n)
        np.add.at(vec, m.rows[idx], m.vals[idx])
        out[int(d[idx[0]])] = vec
    return out


def _giant_step(diags: list[int], n: int) -> int:
    best, best_cost = 1, None
    g = 1
    while g <= n:
        cost = len({d % g for d in diags}) + len({d // g for d in diags})
        if best_cost is None or cost < best_cost:
            best, best_cost = g, cost
        g *= 2
    return best


class VectorProgram:
    """Lowers a graph onto VectorOps with n slots."""

    def __init__(
        self, graph: Graph, params: dict[str, np.ndarray], n: int, ops: VectorOps, tile: int = 1
    ) -> None:
        self.g, self.p, self.n, self.ops, self.tile = graph, params, n, ops, tile

    # -- plaintext vectors are tiled to the backend's slot count ---------------------

    def vec(self, values: np.ndarray) -> np.ndarray:
        v = np.zeros(self.n)
        flat = np.asarray(values, dtype=np.float64).reshape(-1)
        v[: flat.size] = flat
        return np.tile(v, self.tile)

    def linear(self, x, m: Sparse, bias: np.ndarray | None = None):
        if m.out_size > self.n or m.in_size > self.n:
            raise UnsupportedError(
                f"vector lowering: {m.out_size}x{m.in_size} map exceeds {self.n} slots"
            )
        diags = _diagonals(m, self.n)
        if not diags:
            y = self.ops.mul_scalar(x, 0.0)
        else:
            g = _giant_step(list(diags), self.n)
            baby: dict[int, Any] = {}
            acc = None
            for j in sorted({d // g for d in diags}):
                inner = None
                for d in sorted(k for k in diags if k // g == j):
                    i = d % g
                    if i not in baby:
                        baby[i] = x if i == 0 else self.ops.rotate(x, i)
                    # Pre-rotate the diagonal right by j*g so the giant rotation lines it up.
                    term = self.ops.mul_plain(baby[i], self.vec(np.roll(diags[d], j * g)))
                    inner = term if inner is None else self.ops.add(inner, term)
                part = inner if j == 0 else self.ops.rotate(inner, j * g)
                acc = part if acc is None else self.ops.add(acc, part)
            y = acc
        if bias is not None:
            y = self.ops.add_plain(y, self.vec(bias))
        return y

    # -- lowering ----------------------------------------------------------------

    def run(self, x):
        values = {self.g.input_name: x}
        for node in self.g.nodes:
            values[node.name] = self._node(node, [values[i] for i in node.inputs])
        return values[self.g.output]

    def _elementwise(self) -> acts.Ops:
        ops = self.ops

        class _E:
            def mul(self, a, b):
                return ops.mul(a, b)

            def mul_const(self, a, c):
                return ops.mul_scalar(a, float(c))

            def add(self, a, b):
                return ops.add(a, b)

            def add_const(self, a, c):
                return ops.add_scalar(a, float(c))

        return _E()

    def _rowsum_bcast(self, x, shape):
        """Sum over the last dimension, broadcast back to every element of the row."""
        idx = _flat_index(shape)
        d = shape[-1]
        rows = np.repeat(idx.reshape(-1), d)
        cols = np.repeat(idx.reshape(-1, d), d, axis=0).reshape(-1)
        return self.linear(
            x, _sparse(rows, cols, np.ones_like(rows, dtype=np.float64), idx.size, idx.size)
        )

    def _matmul(self, a, sa, b, sb):
        """(..., m, k) x (..., k, n) via expansion to m*k*n slots per batch."""
        batch = int(np.prod(sa[:-2])) if len(sa) > 2 else 1
        m, k = sa[-2], sa[-1]
        nn = sb[-1]
        total = batch * m * k * nn
        if total > self.n:
            raise UnsupportedError(
                f"vector lowering: matrix product needs {total} slots (> {self.n})"
            )
        bi, i, t, j = np.meshgrid(
            np.arange(batch), np.arange(m), np.arange(k), np.arange(nn), indexing="ij"
        )
        out = ((bi * m + i) * k + t) * nn + j
        src_a = (bi * m + i) * k + t
        src_b = (bi * k + t) * nn + j
        ones = np.ones(out.size)
        ua = self.linear(a, _sparse(out, src_a, ones, total, batch * m * k))
        ub = self.linear(b, _sparse(out, src_b, ones, total, batch * k * nn))
        prod = self.ops.mul(ua, ub)
        res = (bi * m + i) * nn + j
        return self.linear(prod, _sparse(res, out, ones, batch * m * nn, total))

    def _node(self, node: Node, ins):
        a, n, op, p = node.attrs, node.name, node.op, self.p
        x = ins[0]
        src = self.g.shape_of(node.inputs[0])
        ew = self._elementwise()
        if op == "conv2d":
            m = conv_matrix(p[f"{n}.weight"], src, a["stride"], a["padding"], a["groups"])
            bias = np.repeat(p[f"{n}.bias"], node.shape[1] * node.shape[2]) if a["bias"] else None
            return self.linear(x, m, bias)
        if op in ("dense", "dot"):
            w = p[f"{n}.weight"].reshape(1, -1) if op == "dot" else p[f"{n}.weight"]
            bias = p[f"{n}.bias"] if op == "dense" and a["bias"] else None
            return self.linear(x, dense_matrix(w), bias)
        if op == "seq_dense":
            # Rowwise W x_s + b on (..., S, D): block-diagonal map over the rows.
            w = p[f"{n}.weight"]
            rows_in = int(np.prod(src[:-1]))
            r, c = np.nonzero(w)
            s_idx = np.repeat(np.arange(rows_in), len(r))
            rows = s_idx * w.shape[0] + np.tile(r, rows_in)
            cols = s_idx * w.shape[1] + np.tile(c, rows_in)
            vals = np.tile(w[r, c], rows_in)
            bias = np.tile(p[f"{n}.bias"], rows_in) if a["bias"] else None
            return self.linear(
                x, _sparse(rows, cols, vals, rows_in * w.shape[0], rows_in * w.shape[1]), bias
            )
        if op == "act":
            kind = a["kind"]
            if kind == "square":
                return self.ops.mul(x, x)
            coeffs = p.get(f"{n}.coeffs") if kind in POLY_ACTS else None
            return acts.activation(
                kind, x, ew, bound=float(p[f"{n}.bound"]), coeffs=coeffs, iterations=a["iterations"]
            )
        if op in ("flatten", "reshape", "bootstrap"):
            if op == "bootstrap":
                raise UnsupportedError("vector lowering: no bootstrapping")
            return x
        if op == "add":
            return self.ops.add(x, ins[1])
        if op == "mul":
            return self.ops.mul(x, ins[1])
        if op == "scale":
            y = self.ops.mul_scalar(x, float(a["factor"]))
            return self.ops.add_scalar(y, float(a["offset"])) if a["offset"] else y
        if op == "slice":
            idx = _flat_index(src)
            sl = [slice(None)] * len(src)
            sl[a["dim"]] = slice(a["start"], a["stop"])
            return self.linear(x, selection(idx[tuple(sl)].reshape(-1), idx.size))
        if op == "concat":
            out_idx = _flat_index(node.shape)
            acc, start = None, 0
            for name, v in zip(node.inputs, ins, strict=True):
                shp = self.g.shape_of(name)
                sl = [slice(None)] * len(shp)
                sl[a["dim"]] = slice(start, start + shp[a["dim"]])
                rows = out_idx[tuple(sl)].reshape(-1)
                part = self.linear(
                    v,
                    _sparse(
                        rows, np.arange(rows.size), np.ones(rows.size), out_idx.size, rows.size
                    ),
                )
                acc = part if acc is None else self.ops.add(acc, part)
                start += shp[a["dim"]]
            return acc
        if op == "transpose":
            idx = np.swapaxes(_flat_index(src), -1, -2).reshape(-1)
            return self.linear(x, selection(idx, idx.size))
        if op == "gather_rows":
            idx = np.take(_flat_index(src), a["indices"], axis=-2).reshape(-1)
            return self.linear(x, selection(idx, int(np.prod(src))))
        if op == "matmul":
            return self._matmul(x, src, ins[1], self.g.shape_of(node.inputs[1]))
        if op == "mean_tokens":
            s, d = src[-2], src[-1]
            rows = np.tile(np.arange(d), s)
            cols = np.arange(s * d)
            return self.linear(x, _sparse(rows, cols, np.full(s * d, 1.0 / s), d, s * d))
        if op == "add_param":
            return self.ops.add_plain(x, self.vec(p[f"{n}.weight"]))
        if op == "add_mask":
            return self.ops.add_plain(x, self.vec(mask_matrix(node, node.shape)))
        if op == "rope":
            cos, sin = rope_tables(src[-2], src[-1], a["head_dim"])
            hd, half = a["head_dim"], a["head_dim"] // 2
            idx = _flat_index(src)
            col = np.arange(src[-1])
            pos_in_head = col % hd
            partner = np.where(pos_in_head < half, col + half, col - half)
            sign = np.where(pos_in_head < half, -1.0, 1.0)
            rot = self.linear(
                x, selection(idx[:, partner].reshape(-1), idx.size, np.tile(sign, src[-2]))
            )
            return self.ops.add(
                self.ops.mul_plain(x, self.vec(cos)), self.ops.mul_plain(rot, self.vec(sin))
            )
        if op == "softmax":
            e = acts.exp_shifted(x, float(p[f"{n}.bound"]), int(p[f"{n}.exp_r"]), ew)
            s = self._rowsum_bcast(e, src)
            return self.ops.mul(
                e, acts.newton_inverse(s, float(p[f"{n}.y0"]), ew, int(p[f"{n}.iters"]))
            )
        if op in ("layernorm", "rmsnorm"):
            d = src[-1]
            c = x
            if op == "layernorm":
                c = self.ops.add(x, self.ops.mul_scalar(self._rowsum_bcast(x, src), -1.0 / d))
            var = self.ops.add_scalar(
                self.ops.mul_scalar(self._rowsum_bcast(self.ops.mul(c, c), src), 1.0 / d),
                float(a["eps"]),
            )
            inv = acts.newton_inv_sqrt(var, float(p[f"{n}.y0"]), ew, int(p[f"{n}.iters"]))
            rows = int(np.prod(src[:-1]))
            y = self.ops.mul_plain(self.ops.mul(c, inv), self.vec(np.tile(p[f"{n}.weight"], rows)))
            if op == "layernorm":
                y = self.ops.add_plain(y, self.vec(np.tile(p[f"{n}.bias"], rows)))
            return y
        raise UnsupportedError(f"vector lowering: {op}")


def prepare(graph: Graph, params: dict[str, np.ndarray]) -> tuple[Graph, dict[str, np.ndarray]]:
    """Fold BatchNorm and turn pools into convolutions (all become sparse linear maps)."""
    g, p = transforms.fold_batchnorm(graph, params)
    return transforms.pools_to_convs(g, p)


def slots_needed(graph: Graph) -> int:
    """Smallest power of two holding every value and matrix-product expansion."""
    sizes = [int(np.prod(graph.input_shape))]
    for n in graph.nodes:
        sizes.append(int(np.prod(n.shape)))
        if n.op == "matmul":
            sa, sb = (graph.shape_of(i) for i in n.inputs)
            sizes.append(int(np.prod(sa)) * sb[-1])
    return 1 << max(1, math.ceil(math.log2(max(sizes))))
