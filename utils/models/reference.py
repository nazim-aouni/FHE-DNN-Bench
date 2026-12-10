"""NumPy evaluation of a model graph (float64, batched), with optional calibration.

`forward(..., calibrate=True)` fills in the derived parameters (BatchNorm statistics,
activation bounds and coefficients, Newton starting points) from the activations it
sees, node by node, so a later node is calibrated on already-calibrated inputs.
"""

from __future__ import annotations

import numpy as np

from fhe_dnn_bench.models import activations as acts
from fhe_dnn_bench.models.ir import POLY_ACTS, Graph, Node

_NP = acts.NumpyOps()


def conv2d(
    x: np.ndarray, w: np.ndarray, b: np.ndarray | None, stride: int, padding: int, groups: int
):
    """x: (B, C, H, W); w: (K, C/groups, R, S)."""
    if padding:
        x = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    k, cg, r, s = w.shape
    win = np.lib.stride_tricks.sliding_window_view(x, (r, s), axis=(2, 3))[:, :, ::stride, ::stride]
    # win: (B, C, Ho, Wo, R, S)
    bsz, _, ho, wo = win.shape[:4]
    win = win.reshape(bsz, groups, cg, ho, wo, r, s)
    wg = w.reshape(groups, k // groups, cg, r, s)
    out = np.einsum("bgchwrs,gkcrs->bgkhw", win, wg, optimize=True).reshape(bsz, k, ho, wo)
    if b is not None:
        out = out + b[None, :, None, None]
    return out


def avgpool(x: np.ndarray, kernel: int, stride: int, padding: int) -> np.ndarray:
    """Average including zero padding (PyTorch's count_include_pad=True)."""
    if padding:
        x = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    win = np.lib.stride_tricks.sliding_window_view(x, (kernel, kernel), axis=(2, 3))
    return win[:, :, ::stride, ::stride].mean(axis=(-1, -2))


MASK_VALUE = -100.0


def mask_matrix(node: Node, shape: tuple[int, ...]) -> np.ndarray:
    """Constant added by an add_mask node to scores of shape (..., S, S)."""
    s = shape[-1]
    if node.attrs["kind"] == "causal":
        m = np.triu(np.full((s, s), MASK_VALUE), k=1)
        return np.broadcast_to(m, shape).copy()
    regions = np.asarray(node.attrs["regions"])  # (windows, S)
    same = regions[:, :, None] == regions[:, None, :]
    return np.where(same, 0.0, MASK_VALUE).reshape(shape)


def rope_tables(seq: int, dim: int, head_dim: int, base: float = 10000.0):
    """cos and sin tables (S, D) for rotary embeddings applied per head (rotate-half form)."""
    half = head_dim // 2
    freqs = base ** (-np.arange(half) / half)
    angles = np.arange(seq)[:, None] * freqs[None, :]  # (S, half)
    cos = np.concatenate([np.cos(angles)] * 2, axis=1)
    sin = np.concatenate([np.sin(angles)] * 2, axis=1)
    reps = dim // head_dim
    return np.tile(cos, (1, reps)), np.tile(sin, (1, reps))


def rotate_half(x: np.ndarray, head_dim: int) -> np.ndarray:
    """Per head: (x1, x2) -> (-x2, x1)."""
    shp = x.shape
    h = x.reshape(*shp[:-1], shp[-1] // head_dim, 2, head_dim // 2)
    return np.concatenate([-h[..., 1:2, :], h[..., 0:1, :]], axis=-2).reshape(shp)


def _bcast(v: np.ndarray, ndim_sample: int) -> np.ndarray:
    """Per-channel vector broadcast over (B, C, ...) with ndim_sample sample dims."""
    return v.reshape((1, -1) + (1,) * (ndim_sample - 1))


def _rowsum(x: np.ndarray) -> np.ndarray:
    return x.sum(axis=-1, keepdims=True)


def forward(
    graph: Graph,
    params: dict[str, np.ndarray],
    x: np.ndarray,
    *,
    calibrate: bool = False,
    trace: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Evaluate the graph on a batch x of shape (B, *graph.input_shape)."""
    values: dict[str, np.ndarray] = {graph.input_name: np.asarray(x, dtype=np.float64)}
    for node in graph.nodes:
        ins = [values[i] for i in node.inputs]
        values[node.name] = _eval(node, ins, params, calibrate)
        if trace is not None:
            trace[node.name] = values[node.name]
        # Free tensors no later node reads (large models).
        for name in node.inputs:
            if name != graph.input_name and not any(
                name in n.inputs for n in graph.nodes[graph.nodes.index(node) + 1 :]
            ):
                values.pop(name, None)
    return values[graph.output]


def _eval(
    node: Node, ins: list[np.ndarray], p: dict[str, np.ndarray], calibrate: bool
) -> np.ndarray:
    a, n, x = node.attrs, node.name, ins[0]
    op = node.op
    if op == "conv2d":
        return conv2d(
            x, p[f"{n}.weight"], p.get(f"{n}.bias"), a["stride"], a["padding"], a["groups"]
        )
    if op in ("dense", "seq_dense"):
        y = x @ p[f"{n}.weight"].T
        return y + p[f"{n}.bias"] if a["bias"] else y
    if op == "dot":
        return (x @ p[f"{n}.weight"])[:, None]
    if op == "batchnorm":
        sample_ndim = x.ndim - 1
        if calibrate:
            axes = (0, *tuple(range(2, x.ndim)))
            p[f"{n}.running_mean"] = x.mean(axis=axes)
            p[f"{n}.running_var"] = x.var(axis=axes)
        scale = p[f"{n}.weight"] / np.sqrt(p[f"{n}.running_var"] + a["eps"])
        shift = p[f"{n}.bias"] - p[f"{n}.running_mean"] * scale
        return x * _bcast(scale, sample_ndim) + _bcast(shift, sample_ndim)
    if op == "act":
        kind = a["kind"]
        if kind == "square":
            return x * x
        if calibrate:
            if kind == "poly":
                p[f"{n}.bound"] = np.array(1.0)
                p[f"{n}.coeffs"] = np.asarray(a["coefficients"], dtype=np.float64)
            else:
                p[f"{n}.bound"] = np.array(acts.bound_for(float(np.max(np.abs(x)))))
                if kind in POLY_ACTS:
                    bound = float(p[f"{n}.bound"])
                    p[f"{n}.coeffs"] = acts.fit_coefficients(kind, bound, a["degree"])
        return acts.activation(
            kind,
            x,
            _NP,
            bound=float(p[f"{n}.bound"]),
            coeffs=p.get(f"{n}.coeffs"),
            iterations=a["iterations"],
        )
    if op == "avgpool":
        return avgpool(x, a["kernel"], a["stride"], a["padding"])
    if op == "global_avgpool":
        return x.mean(axis=(2, 3), keepdims=True)
    if op == "flatten":
        return x.reshape(x.shape[0], -1)
    if op == "add":
        return ins[0] + ins[1]
    if op == "mul":
        return ins[0] * ins[1]
    if op == "scale":
        return x * a["factor"] + a["offset"]
    if op == "bootstrap":
        return x
    if op == "reshape":
        return x.reshape((x.shape[0], *a["shape"]))
    if op == "gather_rows":
        return np.take(x, a["indices"], axis=-2)
    if op == "add_mask":
        return x + mask_matrix(node, x.shape[1:])[None]
    if op == "rope":
        cos, sin = rope_tables(x.shape[-2], x.shape[-1], a["head_dim"])
        return x * cos + rotate_half(x, a["head_dim"]) * sin
    if op == "mean_tokens":
        return x.mean(axis=-2)
    if op == "add_param":
        return x + p[f"{n}.weight"]
    if op == "matmul":
        return ins[0] @ ins[1]
    if op == "transpose":
        return np.swapaxes(x, -1, -2)
    if op == "slice":
        idx = [slice(None)] * x.ndim
        idx[a["dim"] + 1] = slice(a["start"], a["stop"])
        return x[tuple(idx)]
    if op == "concat":
        return np.concatenate(ins, axis=a["dim"] + 1)
    if op == "softmax":
        if calibrate:
            shift = acts.bound_for(max(float(np.max(x)), 0.0))
            r = acts.exp_exponent(acts.bound_for(shift - float(np.min(x))))
            sums = _rowsum(acts.exp_shifted(x, shift, r, _NP))
            lo, hi = float(sums.min()), float(sums.max())
            y0 = acts.newton_start(lo, hi, False)
            p[f"{n}.bound"] = np.array(shift)
            p[f"{n}.exp_r"] = np.array(float(r))
            p[f"{n}.y0"] = np.array(y0)
            p[f"{n}.iters"] = np.array(float(acts.newton_iterations(lo, hi, y0, False)))
        e = acts.exp_shifted(x, float(p[f"{n}.bound"]), int(p[f"{n}.exp_r"]), _NP)
        inv = acts.newton_inverse(_rowsum(e), float(p[f"{n}.y0"]), _NP, int(p[f"{n}.iters"]))
        return e * inv
    if op in ("layernorm", "rmsnorm"):
        d = x.shape[-1]
        centered = x - _rowsum(x) / d if op == "layernorm" else x
        var = _rowsum(centered * centered) / d + a["eps"]
        if calibrate:
            lo, hi = float(var.min()), float(var.max())
            y0 = acts.newton_start(lo, hi, True)
            p[f"{n}.y0"] = np.array(y0)
            p[f"{n}.iters"] = np.array(float(acts.newton_iterations(lo, hi, y0, True)))
        inv = acts.newton_inv_sqrt(var, float(p[f"{n}.y0"]), _NP, int(p[f"{n}.iters"]))
        y = centered * inv * p[f"{n}.weight"]
        return y + p[f"{n}.bias"] if op == "layernorm" else y
    raise NotImplementedError(op)
