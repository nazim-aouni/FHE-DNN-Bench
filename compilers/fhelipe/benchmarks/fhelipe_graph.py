"""Shared model graph -> Fhelipe tensor-DSL application, in Fhelipe's own idioms.

Fhelipe tensors have power-of-two dimensions, so every value is zero-extended
(`pad_pow_2` in fheapps/lola/shared.py) and its true shape is tracked:
* convolutions use tensorfhe.lib.conv2d_raw with zero-padded weights; the region past the
  true output size holds partial sums, so it is masked (one plaintext product) before any
  later convolution, pooling or reduction reads it;
* dense layers use tensorfhe.lib.mul_mv with the weight reshaped to the padded input
  (flatten is implicit, as in fheapps/lola/base_mnist.py);
* sequence layers multiply by public weights with replicate/sum, ciphertext products use
  replicate on both operands, row sums use sum + replicate;
* BatchNorm is folded and grouped convolutions are expanded; Fhelipe places bootstrapping.

Planning (`plan`) is pure NumPy: it lowers the graph to steps and prepares every public
tensor (padded). `emit` replays the steps with tensorfhe, either on real tensors (inside
the app) or on TorchInput values (plaintext check).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fhe_dnn_bench.models import activations as A
from fhe_dnn_bench.models import build_graph, transforms
from fhe_dnn_bench.models.ir import POLY_ACTS, Graph, Node
from fhe_dnn_bench.models.reference import mask_matrix, rope_tables
from fhe_dnn_bench.spec import BenchSpec, find_spec
from fhe_dnn_bench.status import UnsupportedError

UNSUPPORTED_OPS = {
    "reshape": "Fhelipe tensors cannot be reshaped once encrypted",
    "gather_rows": "token permutations would need a reshape of encrypted tensors",
    "bootstrap": "bootstrapping is placed by the compiler; it cannot be requested alone",
}


def p2(d: int) -> int:
    return 1 << max(0, math.ceil(math.log2(max(d, 1))))


def pad_to(arr: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    out = np.zeros(shape)
    out[tuple(slice(0, s) for s in arr.shape)] = arr
    return out


@dataclass
class Val:
    true: tuple[int, ...]
    padded: tuple[int, ...]
    dirty: bool = False  # padded region holds garbage


@dataclass
class Plan:
    graph: Graph
    steps: list[tuple] = field(default_factory=list)
    public: dict[str, np.ndarray] = field(default_factory=dict)
    vals: dict[str, Val] = field(default_factory=dict)
    input_slices: dict[str, tuple[int, int, int]] = field(default_factory=dict)

    def pub(self, name: str, arr: np.ndarray) -> str:
        key = name.replace(".", "_")
        self.public[key] = np.asarray(arr, dtype=np.float64)
        return key


def _padded(shape) -> tuple[int, ...]:
    return tuple(p2(d) for d in shape)


def plan(graph: Graph, params: dict[str, np.ndarray]) -> Plan:
    bad = graph.ops() & set(UNSUPPORTED_OPS)
    if bad:
        raise UnsupportedError("fhelipe: " + "; ".join(UNSUPPORTED_OPS[o] for o in sorted(bad)))
    g, p = transforms.merge_concat_convs(graph, params)
    g, p = transforms.fold_batchnorm(g, p)
    g, p = transforms.expand_groups(g, p)
    pl = Plan(g)
    # The input is encrypted whole unless only slices of it are used (as in fheapps/rnn).
    users = g.users(g.input_name)
    if users and all(u.op == "slice" and u.attrs["dim"] == 0 for u in users):
        for u in users:
            pl.input_slices[u.name] = (u.attrs["start"], u.attrs["stop"], 0)
    else:
        pl.steps.append(("input", g.input_name))
    pl.vals[g.input_name] = Val(tuple(g.input_shape), _padded(g.input_shape))
    for node in g.nodes:
        _plan_node(pl, node, p)
    return pl


def _clean(pl: Plan, name: str) -> str:
    """Mask the padded region of a dirty value; returns the clean value's name."""
    v = pl.vals[name]
    if not v.dirty:
        return name
    mask = pad_to(np.ones(v.true), v.padded)
    out = f"{name}__clean"
    pl.steps.append(("mul_pub", out, name, pl.pub(f"{name}.mask", mask)))
    pl.vals[out] = Val(v.true, v.padded, False)
    return out


def _seq_linear(pl: Plan, out: str, x: str, w: np.ndarray, b: np.ndarray | None, base: str) -> None:
    """Y = X W^T (+ b) on the last dimension of a (..., D) value."""
    v = pl.vals[x]
    o = w.shape[0]
    op_ = p2(o)
    wp = pad_to(w, (op_, v.padded[-1]))
    bias = None
    if b is not None:
        bias = pl.pub(f"{base}.bias_full", np.broadcast_to(pad_to(b, (op_,)), (*v.padded[:-1], op_)))
    pl.steps.append(("seq_linear", out, x, pl.pub(f"{base}.weight", wp), bias))
    pl.vals[out] = Val((*v.true[:-1], o), (*v.padded[:-1], op_), v.dirty and len(v.true) > 1)


def _plan_node(pl: Plan, node: Node, p: dict[str, np.ndarray]) -> None:
    a, n, op = node.attrs, node.name, node.op
    out_true = tuple(node.shape)
    if n in pl.input_slices:
        start, stop, _ = pl.input_slices[n]
        src = pl.vals[node.inputs[0]]
        true = (stop - start, *src.true[1:])
        pl.steps.append(("input_slice", n, start, stop, _padded(true)))
        pl.vals[n] = Val(true, _padded(true))
        return
    ins = list(node.inputs)
    if op == "conv2d":
        x = _clean(pl, ins[0])
        v = pl.vals[x]
        if a["stride"] not in (1, 2, 4) or a["padding"] > (a["kernel"] - 1) // 2:
            raise UnsupportedError(f"fhelipe: conv {n} (stride {a['stride']}, padding {a['padding']})")
        k = a["kernel"]
        cout = a["out_channels"]
        w = pad_to(p[f"{n}.weight"], (p2(cout), v.padded[0], k, k))
        pad_shape = (p2(cout), v.padded[1] // a["stride"], v.padded[2] // a["stride"])
        bias = None
        if a["bias"]:
            full = np.broadcast_to(p[f"{n}.bias"][:, None, None], out_true)
            bias = pl.pub(f"{n}.bias_full", pad_to(full, pad_shape))
        pl.steps.append(("conv", n, x, pl.pub(f"{n}.weight", w), a["stride"], a["padding"], bias))
        dirty = pad_shape[1:] != out_true[1:]
        pl.vals[n] = Val(out_true, pad_shape, dirty)
        return
    if op in ("dense", "dot"):
        x = ins[0]
        v = pl.vals[x]
        w = p[f"{n}.weight"].reshape(1, -1) if op == "dot" else p[f"{n}.weight"]
        o = w.shape[0]
        w = w.reshape(o, *v.true)  # flatten is implicit: weight takes the input's layout
        wp = pad_to(w, (p2(o), *v.padded))
        bias = pl.pub(f"{n}.bias", pad_to(p[f"{n}.bias"], (p2(o),))) if op == "dense" and a["bias"] else None
        pl.steps.append(("mv", n, x, pl.pub(f"{n}.weight", wp), bias))
        pl.vals[n] = Val(out_true, (p2(o),), False)
        return
    if op == "seq_dense":
        _seq_linear(pl, n, ins[0], p[f"{n}.weight"], p.get(f"{n}.bias") if a["bias"] else None, n)
        return
    if op == "act":
        v = pl.vals[ins[0]]
        kind = a["kind"]
        coeffs = p.get(f"{n}.coeffs") if kind in POLY_ACTS else None
        bound = float(p[f"{n}.bound"]) if kind != "square" else 1.0
        pl.steps.append(("act", n, ins[0], kind, bound, None if coeffs is None else list(coeffs), a["iterations"]))
        # A polynomial with a constant term turns zero padding into garbage.
        pl.vals[n] = Val(v.true, v.padded, v.dirty or kind != "square")
        return
    if op == "avgpool":
        x = _clean(pl, ins[0])
        v = pl.vals[x]
        k, s, pad = a["kernel"], a["stride"], a["padding"]
        if s not in (1, 2, 4):
            raise UnsupportedError(f"fhelipe: pool stride {s}")
        # tensorfhe.lib.avg_pool2d centres its window (zero padding (k - 1) / 2 for odd k);
        # unpadded pools are a sum of shifted copies followed by a stride.
        if pad and not (k % 2 == 1 and pad == (k - 1) // 2):
            raise UnsupportedError(f"fhelipe: pool {n} (kernel {k}, padding {pad})")
        pre = "centered" if pad else "unpadded"
        pad_shape = (v.padded[0], v.padded[1] // s, v.padded[2] // s)
        pl.steps.append(("avgpool", n, x, k, s, pre))
        pl.vals[n] = Val(out_true, pad_shape, pad_shape[1:] != out_true[1:])
        return
    if op == "global_avgpool":
        x = _clean(pl, ins[0])
        v = pl.vals[x]
        pl.steps.append(("gap", n, x, 1.0 / (v.true[1] * v.true[2])))
        pl.vals[n] = Val((out_true[0],), (v.padded[0],), False)  # kept as a channel vector
        return
    if op == "flatten":
        # Implicit: the next mul_mv takes the input's layout (a pooled map is already a vector).
        pl.steps.append(("alias", n, ins[0]))
        pl.vals[n] = pl.vals[ins[0]]
        return
    if op in ("add", "mul"):
        va, vb = pl.vals[ins[0]], pl.vals[ins[1]]
        if va.padded != vb.padded:
            raise UnsupportedError(f"fhelipe: {op} of differently padded values")
        pl.steps.append((op, n, ins[0], ins[1]))
        pl.vals[n] = Val(va.true, va.padded, va.dirty or vb.dirty)
        return
    if op == "scale":
        v = pl.vals[ins[0]]
        pl.steps.append(("scale", n, ins[0], float(a["factor"]), float(a["offset"])))
        pl.vals[n] = Val(v.true, v.padded, v.dirty or a["offset"] != 0)
        return
    if op == "slice":
        v = pl.vals[ins[0]]
        dim = a["dim"]
        if dim != len(v.true) - 1:
            raise UnsupportedError("fhelipe: slices of encrypted values on the last dimension only")
        d = v.true[-1]
        sel = np.zeros((a["stop"] - a["start"], d))
        sel[np.arange(sel.shape[0]), a["start"] + np.arange(sel.shape[0])] = 1.0
        _seq_linear(pl, n, ins[0], sel, None, n)
        return
    if op == "concat":
        if a["dim"] != len(out_true) - 1:
            raise UnsupportedError("fhelipe: concatenation on the last dimension only")
        total, offset, parts = out_true[-1], 0, []
        for i, name in enumerate(ins):
            size = pl.vals[name].true[-1]
            place = np.zeros((total, size))
            place[offset + np.arange(size), np.arange(size)] = 1.0
            part = f"{n}__part{i}"
            if len(out_true) == 1:
                vp = pl.vals[name]
                pl.steps.append(("mv", part, name, pl.pub(f"{part}.weight", pad_to(place, (p2(total), *vp.padded))), None))
                pl.vals[part] = Val((total,), (p2(total),), False)
            else:
                _seq_linear(pl, part, name, place, None, part)
            parts.append(part)
            offset += size
        acc = parts[0]
        for i, part in enumerate(parts[1:], start=1):
            nxt = n if i == len(parts) - 1 else f"{n}__acc{i}"
            pl.steps.append(("add", nxt, acc, part))
            pl.vals[nxt] = Val(out_true, pl.vals[part].padded, any(pl.vals[q].dirty for q in parts))
            acc = nxt
        if len(parts) == 1:
            pl.steps.append(("alias", n, acc))
            pl.vals[n] = pl.vals[acc]
        return
    if op == "matmul":
        xa, xb = _clean(pl, ins[0]), _clean(pl, ins[1])
        va, vb = pl.vals[xa], pl.vals[xb]
        pl.steps.append(("matmul", n, xa, xb))
        pl.vals[n] = Val(out_true, (*va.padded[:-1], vb.padded[-1]), False)
        return
    if op == "transpose":
        v = pl.vals[ins[0]]
        pl.steps.append(("transpose", n, ins[0]))
        sw = lambda t: (*t[:-2], t[-1], t[-2])  # noqa: E731
        pl.vals[n] = Val(sw(v.true), sw(v.padded), v.dirty)
        return
    if op in ("softmax", "layernorm", "rmsnorm"):
        x = _clean(pl, ins[0])
        v = pl.vals[x]
        colmask = None
        if v.padded[-1] != v.true[-1]:
            colmask = pl.pub(f"{n}.colmask", pad_to(np.ones(v.true), v.padded))
        consts = {k: float(p[f"{n}.{k}"]) for k in ("bound", "exp_r", "y0", "iters") if f"{n}.{k}" in p}
        extra = {}
        if op != "softmax":
            rows = v.padded[:-1]
            extra["weight"] = pl.pub(f"{n}.weight_full", np.broadcast_to(pad_to(p[f"{n}.weight"], (v.padded[-1],)), v.padded))
            if op == "layernorm":
                extra["bias"] = pl.pub(f"{n}.bias_full", np.broadcast_to(pad_to(p[f"{n}.bias"], (v.padded[-1],)), (*rows, v.padded[-1])))
            extra["eps"] = float(a["eps"])
            extra["d"] = v.true[-1]
        pl.steps.append((op, n, x, colmask, consts, extra))
        pl.vals[n] = Val(v.true, v.padded, True)
        return
    if op in ("add_param", "add_mask"):
        v = pl.vals[ins[0]]
        const = p[f"{n}.weight"] if op == "add_param" else mask_matrix(node, node.shape)
        pl.steps.append(("add_pub", n, ins[0], pl.pub(f"{n}.const", pad_to(np.asarray(const), v.padded))))
        pl.vals[n] = Val(v.true, v.padded, True)
        return
    if op == "rope":
        v = pl.vals[ins[0]]
        cos, sin = rope_tables(v.true[-2], v.true[-1], a["head_dim"])
        d, hd = v.true[-1], a["head_dim"]
        rot = np.zeros((d, d))  # rotate_half as a matrix acting on rows
        for h0 in range(0, d, hd):
            half = hd // 2
            for i in range(half):
                rot[h0 + i, h0 + half + i] = -1.0
                rot[h0 + half + i, h0 + i] = 1.0
        _seq_linear(pl, f"{n}__rot", ins[0], rot, None, f"{n}_rot")
        pl.steps.append(("rope", n, ins[0], f"{n}__rot", pl.pub(f"{n}.cos", pad_to(cos, v.padded)),
                         pl.pub(f"{n}.sin", pad_to(sin, v.padded))))
        pl.vals[n] = Val(v.true, v.padded, v.dirty)
        return
    if op == "mean_tokens":
        x = _clean(pl, ins[0])
        v = pl.vals[x]
        pl.steps.append(("mean_rows", n, x, 1.0 / v.true[-2]))
        pl.vals[n] = Val(out_true, (v.padded[-1],), False)
        return
    raise UnsupportedError(f"fhelipe: {op}")


# -- replay with tensorfhe ------------------------------------------------------------


class _Ops:
    def mul(self, a, b):
        return a * b

    def mul_const(self, a, c):
        return a * float(c)

    def add(self, a, b):
        return a + b

    def add_const(self, a, c):
        return a + float(c)


def emit(pl: Plan, secret, public) -> Any:
    """Replay the plan. secret(shape) / public(name) return tensorfhe inputs."""
    from tensorfhe.lib import avg_pool2d, conv2d_raw, mul_mv

    ops = _Ops()
    g = pl.graph
    env: dict[str, Any] = {}
    raw = secret(pl.vals[g.input_name].true)  # unencrypted input, sliced or encrypted below

    def pad_input(x, true, padded):
        for dim, (t, pd) in enumerate(zip(true, padded)):
            if t != pd:
                x = x.extend(dim=dim, size=pd)
        return x

    for step in pl.steps:
        kind, out = step[0], step[1]
        if kind == "input":
            v = pl.vals[out]
            env[out] = pad_input(raw, v.true, v.padded).enc()
        elif kind == "input_slice":
            _, out, start, stop, padded = step
            x = raw[start] if stop == start + 1 and len(pl.vals[out].true) > 1 else raw[start:stop]
            if stop == start + 1 and len(pl.vals[out].true) > 1:
                x = x.reshape(pl.vals[out].true)
            env[out] = pad_input(x, pl.vals[out].true, padded).enc()
        elif kind == "alias":
            env[out] = env[step[2]]
        elif kind == "mul_pub":
            env[out] = env[step[2]] * public(step[3])
        elif kind == "add_pub":
            env[out] = env[step[2]] + public(step[3])
        elif kind == "conv":
            _, out, x, w, s, pad, bias = step
            y = conv2d_raw(env[x], public(w), stride=(s, s), padding=(pad, pad))
            env[out] = y + public(bias) if bias else y
        elif kind == "mv":
            _, out, x, w, bias = step
            y = mul_mv(public(w), env[x])
            env[out] = y + public(bias) if bias else y
        elif kind == "seq_linear":
            _, out, x, w, bias = step
            xv = env[x]
            wv = public(w)
            o, d = wv.shape
            rows = xv.shape[:-1]
            prod = xv.replicate(dim=len(rows), n=o) * wv.reshape((1,) * len(rows) + (o, d)).broadcast_to((*rows, o, d))
            y = prod.sum(dim=-1)
            env[out] = y + public(bias) if bias else y
        elif kind == "act":
            _, out, x, akind, bound, coeffs, iters = step
            env[out] = A.activation(akind, env[x], ops, bound=bound,
                                    coeffs=None if coeffs is None else np.asarray(coeffs), iterations=iters)
        elif kind == "avgpool":
            _, out, x, k, s, mode = step
            xv = env[x]
            if mode == "centered":
                env[out] = avg_pool2d(xv, k, s)
            else:
                acc = None
                for dy in range(k):
                    row = xv.shift(dim=-2, by=-dy) if dy else xv
                    for dx in range(k):
                        tap = row.shift(dim=-1, by=-dx) if dx else row
                        acc = tap if acc is None else acc + tap
                if s > 1:
                    acc = acc.stride(dim=-1, by=s).stride(dim=-2, by=s)
                env[out] = acc * (1.0 / (k * k))
        elif kind == "gap":
            _, out, x, scale = step
            env[out] = env[x].sum(dim=-1).sum(dim=-1) * scale
        elif kind in ("add", "mul"):
            a_, b_ = env[step[2]], env[step[3]]
            env[out] = a_ + b_ if kind == "add" else a_ * b_
        elif kind == "scale":
            _, out, x, f, o = step
            y = env[x] * f
            env[out] = y + o if o else y
        elif kind == "matmul":
            _, out, xa, xb = step
            a_, b_ = env[xa], env[xb]
            m, k = a_.shape[-2], a_.shape[-1]
            n_ = b_.shape[-1]
            lead = len(a_.shape) - 2
            left = a_.replicate(dim=lead + 1, n=n_)  # (..., m, n, k)
            right = b_.T.replicate(dim=lead, n=m)  # (..., m, n, k)
            env[out] = (left * right).sum(dim=-1)
        elif kind == "transpose":
            env[out] = env[step[2]].T
        elif kind == "softmax":
            _, out, x, colmask, c, _extra = step
            e = A.exp_shifted(env[x], c["bound"], int(c["exp_r"]), ops)
            if colmask:
                e = e * public(colmask)
            s = _row_bcast(e)
            env[out] = e * A.newton_inverse(s, c["y0"], ops, int(c["iters"]))
        elif kind in ("layernorm", "rmsnorm"):
            _, out, x, colmask, c, ex = step
            xv = env[x]
            d = ex["d"]
            cen = xv
            if kind == "layernorm":
                cen = xv + _row_bcast(xv) * (-1.0 / d)
                if colmask:
                    cen = cen * public(colmask)
            var = _row_bcast(cen * cen) * (1.0 / d) + ex["eps"]
            inv = A.newton_inv_sqrt(var, c["y0"], ops, int(c["iters"]))
            y = cen * inv * public(ex["weight"])
            env[out] = y + public(ex["bias"]) if kind == "layernorm" else y
        elif kind == "rope":
            _, out, x, xr, cos, sin = step
            env[out] = env[x] * public(cos) + env[xr] * public(sin)
        elif kind == "mean_rows":
            _, out, x, scale = step
            env[out] = env[x].sum(dim=-2) * scale
        else:
            raise UnsupportedError(f"fhelipe: step {kind}")
    return env[g.output]


def _row_bcast(x):
    """Sum over the last dimension, replicated back over it."""
    n = x.shape[-1]
    return x.sum(dim=-1).replicate(dim=len(x.shape) - 1, n=n)


def crop(tensor, true_shape) -> np.ndarray:
    arr = np.asarray(tensor, dtype=np.float64)
    return arr[tuple(slice(0, s) for s in true_shape)].reshape(-1)


# -- app wiring -------------------------------------------------------------------------


def spec_for_app(bench_id: str) -> BenchSpec:
    """The spec with the variant the driver passes in FHE_BENCH_VARIANT (JSON)."""
    spec = find_spec(bench_id)
    variant = json.loads(os.environ.get("FHE_BENCH_VARIANT", "{}") or "{}")
    if variant:
        spec = spec.model_copy(update={"base_variant": {**spec.base_variant, **variant}})
    return spec


def make_app(bench_id: str):
    """A tensorfhe App class for one benchmark (what each benchmarks/.../app.py runs)."""
    import tensorfhe as tfhe
    import tensorfhe.app.actions as act
    import torch
    from tensorfhe.app.actions import PopulateDs, PopulateShared
    from tensorfhe.app.actions.action import Action
    from tensorfhe.app.actions.ds_select import DatasetRangeSelectMixin

    from fhe_dnn_bench.weights import generate_inputs, load_weights

    spec = spec_for_app(bench_id)
    graph = build_graph(spec)

    _cache: dict[str, Plan] = {}

    def get_plan() -> Plan:
        if "plan" not in _cache:
            _cache["plan"] = plan(graph, load_weights(spec))
        return _cache["plan"]

    class SharedWeights(PopulateShared):
        help = f"Write the prepared {bench_id} public tensors"

        def shared_in(self, exe):
            return {k: torch.tensor(v, dtype=torch.float64) for k, v in get_plan().public.items()}

    class SpecInputs(PopulateDs):
        help = f"Write the {bench_id} spec inputs, one dataset per sample"

        def ds_in(self, exe):
            return [torch.tensor(x, dtype=torch.float64) for x in generate_inputs(spec)]

    class ExportOutputs(DatasetRangeSelectMixin, Action):
        name = "fdb-out"
        help = "Print decrypted outputs (out_unenc), cropped to the true output shape, as JSON"

        def run(self, exe):
            outputs = {}
            true_shape = graph.output_shape
            for ds in self.selected_datasets(exe):
                tensor = (ds / "out_unenc" / tfhe.stdout).read_tensor()
                outputs[ds.name] = crop(torch.as_tensor(tensor).numpy(), true_shape).tolist()
            return json.dumps(outputs)

    class GraphApp(tfhe.App):
        actions = {*act.base_actions, SharedWeights, SpecInputs, ExportOutputs}

        def __init__(self, **kwargs):
            pl = get_plan()
            y = emit(
                pl,
                secret=lambda shape: tfhe.secret_in(tfhe.stdin, tuple(shape)),
                public=lambda name: tfhe.public_in(name, pl.public[name].shape),
            )
            super().__init__(out=y)

    GraphApp.__name__ = "".join(part.title() for part in bench_id.split("_"))
    return GraphApp
