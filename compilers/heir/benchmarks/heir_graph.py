"""Shared model graph -> linalg-on-tensors MLIR for HEIR's --torch-linalg-to-ckks pipeline.

The emitted IR uses the idioms of HEIR's own examples at the pinned commit
(tests/Examples/common/lola.mlir, lenet/, conv2d_nchw_padded.mlir,
lattigo/ckks/conv_pool_fusion, lattigo/ckks/mean): tensor.pad + linalg.conv_2d_nchw_fchw,
linalg.matmul with the transposed weight, linalg.pooling_nchw_sum followed by a scaling,
linalg.generic for elementwise arithmetic and reductions, and dense_resource constants.

Layouts: images are 1xCxHxW, vectors 1xN, sequences SxD (windows WxSxD). BatchNorm is
folded and grouped convolutions are expanded first. Slices use tensor.extract_slice;
concatenations, token permutations, RoPE's rotate-half and mean pooling are plaintext
matrix products with 0/1 (or signed, or 1/S) constants, which keeps the IR to linalg ops
HEIR lowers. Fixed-model activations, softmax and LayerNorm are elementwise and
reduction generics following fhe_dnn_bench/models/activations.py.
"""

from __future__ import annotations

import math

import numpy as np

from fhe_dnn_bench.models import activations as A
from fhe_dnn_bench.models import build_graph, transforms
from fhe_dnn_bench.models.ir import POLY_ACTS, Graph, Node
from fhe_dnn_bench.models.reference import mask_matrix, rope_tables
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import UnsupportedError

#: Largest constant matrix emitted for a permutation/selection (entries).
MAX_PLAIN_MATRIX = 1 << 24
SLOT_CAP = 1 << 15


def ttype(shape: tuple[int, ...]) -> str:
    return "tensor<" + "x".join(str(d) for d in shape) + "xf32>"


def _f(x: float) -> str:
    return f"{float(np.float32(x)):.9e}"


class Mlir:
    """SSA text builder with dense_resource constants."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.blobs: dict[str, np.ndarray] = {}
        self.maps: dict[str, str] = {}
        self._n = 0
        self._scalars: dict[str, str] = {}

    def fresh(self, prefix: str = "v") -> str:
        self._n += 1
        return f"%{prefix}{self._n}"

    def emit(self, line: str) -> None:
        self.lines.append(line)

    def scalar(self, value: float) -> str:
        key = _f(value)
        if key not in self._scalars:
            name = self.fresh("s")
            self.emit(f"{name} = arith.constant {key} : f32")
            self._scalars[key] = name
        return self._scalars[key]

    def const(self, value: np.ndarray) -> str:
        arr = np.ascontiguousarray(np.asarray(value, dtype="<f4"))
        name = self.fresh("c")
        blob = f"blob_{len(self.blobs)}"
        self.blobs[blob] = arr
        self.emit(f"{name} = arith.constant dense_resource<{blob}> : {ttype(arr.shape)}")
        return name

    def amap(self, rank: int, dims: tuple[int, ...]) -> str:
        """Affine map (d0..d{rank-1}) -> (dims...)."""
        ds = ", ".join(f"d{i}" for i in range(rank))
        out = ", ".join(f"d{i}" for i in dims)
        text = f"affine_map<({ds}) -> ({out})>"
        if text not in self.maps:
            self.maps[text] = f"#map{len(self.maps)}"
        return self.maps[text]

    def empty(self, shape) -> str:
        name = self.fresh("e")
        self.emit(f"{name} = tensor.empty() : {ttype(shape)}")
        return name

    def fill(self, shape, value: float) -> str:
        e = self.empty(shape)
        name = self.fresh("f")
        self.emit(f"{name} = linalg.fill ins({self.scalar(value)} : f32) outs({e} : {ttype(shape)}) -> {ttype(shape)}")
        return name

    def generic(self, ins: list[tuple[str, tuple[int, ...]]], shape, body: list[str], out_dims=None,
                in_dims=None, reduce_dims=()) -> str:
        """linalg.generic over the output shape (plus reduce_dims); body uses %a0.. and %acc."""
        rank = len(shape) + len(reduce_dims)
        in_dims = in_dims or [tuple(range(len(s))) for _, s in ins]
        out_dims = out_dims or tuple(range(len(shape)))
        maps = [self.amap(rank, d) for d in in_dims] + [self.amap(rank, out_dims)]
        iters = ", ".join('"reduction"' if i in reduce_dims else '"parallel"' for i in range(rank))
        init = self.fill(shape, 0.0) if reduce_dims else self.empty(shape)
        name = self.fresh("g")
        args = ", ".join(f"%a{i}: f32" for i in range(len(ins)))
        ins_text = ", ".join(v for v, _ in ins)
        ins_types = ", ".join(ttype(s) for _, s in ins)
        self.emit(
            f"{name} = linalg.generic {{indexing_maps = [{', '.join(maps)}], iterator_types = [{iters}]}} "
            f"ins({ins_text} : {ins_types}) outs({init} : {ttype(shape)}) {{"
        )
        self.emit(f"^bb0({args}, %acc: f32):")
        for line in body:
            self.emit("  " + line)
        self.emit(f"}} -> {ttype(shape)}")
        return name

    # -- elementwise helpers ---------------------------------------------------

    def mul(self, a: str, b: str, shape) -> str:
        return self.generic([(a, shape), (b, shape)], shape, ["%r = arith.mulf %a0, %a1 : f32", "linalg.yield %r : f32"])

    def mul_const(self, a: str, c: float, shape) -> str:
        s = self.scalar(c)
        return self.generic([(a, shape)], shape, [f"%r = arith.mulf %a0, {s} : f32", "linalg.yield %r : f32"])

    def add(self, a: str, b: str, shape) -> str:
        return self.generic([(a, shape), (b, shape)], shape, ["%r = arith.addf %a0, %a1 : f32", "linalg.yield %r : f32"])

    def add_const(self, a: str, c: float, shape) -> str:
        s = self.scalar(c)
        return self.generic([(a, shape)], shape, [f"%r = arith.addf %a0, {s} : f32", "linalg.yield %r : f32"])

    def add_tensor_const(self, a: str, value: np.ndarray, shape) -> str:
        return self.add(a, self.const(np.broadcast_to(value, shape)), shape)

    def matmul(self, a: str, sa, b: str, sb, init: str | None = None) -> str:
        shape = (*sa[:-1], sb[-1])
        init = init or self.fill(shape, 0.0)
        name = self.fresh("mm")
        op = "linalg.matmul" if len(sa) == 2 else "linalg.batch_matmul"
        self.emit(f"{name} = {op} ins({a}, {b} : {ttype(sa)}, {ttype(sb)}) outs({init} : {ttype(shape)}) -> {ttype(shape)}")
        return name

    def broadcast(self, v: str, src_shape, shape, dims: list[int]) -> str:
        e = self.empty(shape)
        name = self.fresh("b")
        self.emit(f"{name} = linalg.broadcast ins({v} : {ttype(src_shape)}) outs({e} : {ttype(shape)}) dimensions = {dims}")
        return name

    def reduce_last(self, x: str, shape) -> str:
        """Sum over the last dimension -> shape[:-1]."""
        out = shape[:-1]
        rank = len(shape)
        return self.generic([(x, shape)], out, ["%r = arith.addf %a0, %acc : f32", "linalg.yield %r : f32"],
                            out_dims=tuple(range(rank - 1)), in_dims=[tuple(range(rank))],
                            reduce_dims=(rank - 1,))

    def bcast_last(self, v: str, shape) -> str:
        return self.broadcast(v, shape[:-1], shape, [len(shape) - 1])

    def module(self, name: str, arg_shape, result: str, result_shape) -> str:
        maps = "\n".join(f"{alias} = {text}" for text, alias in self.maps.items())
        body = "\n".join("    " + line for line in self.lines)
        func = (
            f"module {{\n  func.func @{name}(%arg0: {ttype(arg_shape)} {{secret.secret}}) -> {ttype(result_shape)} {{\n"
            f"{body}\n    return {result} : {ttype(result_shape)}\n  }}\n}}\n"
        )
        blobs = ",\n".join(
            f'      {k}: "0x04000000{v.tobytes().hex().upper()}"' for k, v in self.blobs.items()
        )
        resources = f"\n{{-#\n  dialect_resources: {{\n    builtin: {{\n{blobs}\n    }}\n  }}\n#-}}\n" if self.blobs else ""
        return f"{maps}\n{func}{resources}"


class _Ops:
    """activations.Ops over MLIR values of one shape."""

    def __init__(self, m: Mlir, shape) -> None:
        self.m, self.shape = m, shape

    def mul(self, a, b):
        return self.m.mul(a, b, self.shape)

    def mul_const(self, a, c):
        return self.m.mul_const(a, c, self.shape)

    def add(self, a, b):
        return self.m.add(a, b, self.shape)

    def add_const(self, a, c):
        return self.m.add_const(a, c, self.shape)


def mlir_shape(shape: tuple[int, ...], image: bool = True) -> tuple[int, ...]:
    """Images and vectors carry a leading batch dimension of 1; sequences do not."""
    if len(shape) == 1 or (len(shape) == 3 and image):
        return (1, *shape)
    return tuple(shape)


IMAGE_OPS = frozenset({"conv2d", "batchnorm", "act", "avgpool", "global_avgpool", "add", "mul", "scale",
                       "concat"})


def image_values(graph: Graph) -> set[str]:
    """Names of 3-D values that are CxHxW images (as opposed to windowed token tensors)."""
    images = {graph.input_name} if len(graph.input_shape) == 3 else set()
    for n in graph.nodes:
        if len(n.shape) == 3 and n.op in IMAGE_OPS and all(i in images for i in n.inputs):
            images.add(n.name)
    return images


SUPPORTED_OPS = frozenset(
    {"conv2d", "dense", "seq_dense", "batchnorm", "act", "avgpool", "global_avgpool", "flatten", "add",
     "mul", "dot", "slice", "concat", "matmul", "transpose", "scale", "softmax", "layernorm", "rmsnorm",
     "reshape", "gather_rows", "add_param", "add_mask", "rope", "mean_tokens"}
)


def emit_graph(graph: Graph, params: dict[str, np.ndarray], func_name: str) -> str:
    unsupported = graph.ops() - SUPPORTED_OPS
    if unsupported:
        raise UnsupportedError(f"heir: no linalg lowering for {sorted(unsupported)}")
    g, p = transforms.merge_concat_convs(graph, params)
    g, p = transforms.fold_batchnorm(g, p)
    g, p = transforms.expand_groups(g, p)
    m = Mlir()
    images = image_values(g)
    vals: dict[str, tuple[str, tuple[int, ...]]] = {g.input_name: ("%arg0", mlir_shape(g.input_shape))}
    for node in g.nodes:
        vals[node.name] = _emit(m, node, [vals[i] for i in node.inputs], p, g, node.name in images)
    out, shape = vals[g.output]
    return m.module(func_name, mlir_shape(g.input_shape), out, shape)


def _emit(m: Mlir, node: Node, ins, p, g: Graph, image: bool):
    a, n, op = node.attrs, node.name, node.op
    x, xs = ins[0]
    out_shape = mlir_shape(node.shape, image)
    if op == "conv2d":
        pad, k, s = a["padding"], a["kernel"], a["stride"]
        if pad:
            padded = (xs[0], xs[1], xs[2] + 2 * pad, xs[3] + 2 * pad)
            x, xs = _pad(m, x, xs, pad), padded
        w = m.const(p[f"{n}.weight"])
        if a["bias"]:
            init = m.broadcast(m.const(p[f"{n}.bias"]), (a["out_channels"],), out_shape, [0, 2, 3])
        else:
            init = m.fill(out_shape, 0.0)
        name = m.fresh("conv")
        m.emit(
            f"{name} = linalg.conv_2d_nchw_fchw {{dilations = dense<1> : vector<2xi64>, strides = dense<{s}> : vector<2xi64>}} "
            f"ins({x}, {w} : {ttype(xs)}, {ttype(p[f'{n}.weight'].shape)}) outs({init} : {ttype(out_shape)}) -> {ttype(out_shape)}"
        )
        return name, out_shape
    if op in ("dense", "seq_dense", "dot"):
        w = p[f"{n}.weight"].reshape(1, -1) if op == "dot" else p[f"{n}.weight"]
        rows = xs if len(xs) == 2 else (int(np.prod(xs[:-1])), xs[-1])
        if rows != xs:
            x = _reshape(m, x, xs, rows)
        res_shape = (rows[0], w.shape[0])
        if op != "dot" and a["bias"]:
            init = m.broadcast(m.const(p[f"{n}.bias"]), (w.shape[0],), res_shape, [0])
        else:
            init = None
        y = m.matmul(x, rows, m.const(w.T), (w.shape[1], w.shape[0]), init)
        if rows != xs:
            return _reshape(m, y, res_shape, out_shape), out_shape
        return y, res_shape
    if op == "act":
        ops = _Ops(m, xs)
        kind = a["kind"]
        if kind == "square":
            return ops.mul(x, x), xs
        coeffs = p.get(f"{n}.coeffs") if kind in POLY_ACTS else None
        return A.activation(kind, x, ops, bound=float(p[f"{n}.bound"]), coeffs=coeffs,
                            iterations=a["iterations"]), xs
    if op in ("avgpool", "global_avgpool"):
        if op == "global_avgpool":
            k, s, pad = xs[2], xs[2], 0
        else:
            k, s, pad = a["kernel"], a["stride"], a["padding"]
        if pad:
            padded = (xs[0], xs[1], xs[2] + 2 * pad, xs[3] + 2 * pad)
            x, xs = _pad(m, x, xs, pad), padded
        window = m.const(np.ones((k, k)))
        init = m.fill(out_shape, 0.0)
        name = m.fresh("pool")
        m.emit(
            f"{name} = linalg.pooling_nchw_sum {{dilations = dense<1> : vector<2xi64>, strides = dense<{s}> : vector<2xi64>}} "
            f"ins({x}, {window} : {ttype(xs)}, {ttype((k, k))}) outs({init} : {ttype(out_shape)}) -> {ttype(out_shape)}"
        )
        return m.mul_const(name, 1.0 / (k * k), out_shape), out_shape
    if op == "flatten":
        if xs == out_shape:
            return x, xs
        return _reshape(m, x, xs, out_shape), out_shape
    if op in ("add", "mul"):
        return (m.add if op == "add" else m.mul)(x, ins[1][0], xs), xs
    if op == "scale":
        y = m.mul_const(x, a["factor"], xs)
        return (m.add_const(y, a["offset"], xs) if a["offset"] else y), xs
    if op == "slice":
        dim = a["dim"] + len(xs) - len(g.shape_of(node.inputs[0]))
        offs = [0] * len(xs)
        sizes = list(xs)
        offs[dim], sizes[dim] = a["start"], a["stop"] - a["start"]
        name = m.fresh("sl")
        m.emit(
            f"{name} = tensor.extract_slice {x}[{', '.join(map(str, offs))}] [{', '.join(map(str, sizes))}] "
            f"[{', '.join(['1'] * len(xs))}] : {ttype(xs)} to {ttype(tuple(sizes))}"
        )
        return name, tuple(sizes)
    if op == "concat":
        # Last-dimension (or vector) concatenation as a sum of placement products.
        total = out_shape[-1]
        acc, offset = None, 0
        for v, vs in ins:
            size = vs[-1]
            place = np.zeros((size, total))
            place[np.arange(size), offset + np.arange(size)] = 1.0
            rows = vs if len(vs) == 2 else (int(np.prod(vs[:-1])), size)
            src = v if rows == vs else _reshape(m, v, vs, rows)
            part = m.matmul(src, rows, m.const(place), (size, total))
            if rows != vs:
                part = _reshape(m, part, (rows[0], total), out_shape)
            acc = part if acc is None else m.add(acc, part, out_shape)
            offset += size
        if node.attrs["dim"] != len(node.shape) - 1:
            raise UnsupportedError("heir: concatenation is emitted on the last dimension only")
        return acc, out_shape
    if op == "matmul":
        return m.matmul(x, xs, ins[1][0], ins[1][1]), out_shape
    if op == "transpose":
        perm = list(range(len(xs) - 2)) + [len(xs) - 1, len(xs) - 2]
        e = m.empty(out_shape)
        name = m.fresh("tr")
        m.emit(f"{name} = linalg.transpose ins({x} : {ttype(xs)}) outs({e} : {ttype(out_shape)}) permutation = {perm}")
        return name, out_shape
    if op == "softmax":
        ops = _Ops(m, xs)
        e = A.exp_shifted(x, float(p[f"{n}.bound"]), int(p[f"{n}.exp_r"]), ops)
        s = m.bcast_last(m.reduce_last(e, xs), xs)
        inv = A.newton_inverse(s, float(p[f"{n}.y0"]), ops, int(p[f"{n}.iters"]))
        return m.mul(e, inv, xs), xs
    if op in ("layernorm", "rmsnorm"):
        ops = _Ops(m, xs)
        d = xs[-1]
        c = x
        if op == "layernorm":
            mean = m.bcast_last(m.reduce_last(x, xs), xs)
            c = m.add(x, m.mul_const(mean, -1.0 / d, xs), xs)
        var = m.add_const(m.mul_const(m.bcast_last(m.reduce_last(m.mul(c, c, xs), xs), xs), 1.0 / d, xs),
                          a["eps"], xs)
        inv = A.newton_inv_sqrt(var, float(p[f"{n}.y0"]), ops, int(p[f"{n}.iters"]))
        y = m.mul(m.mul(c, inv, xs), m.const(np.broadcast_to(p[f"{n}.weight"], xs)), xs)
        if op == "layernorm":
            y = m.add_tensor_const(y, p[f"{n}.bias"], xs)
        return y, xs
    if op == "add_param":
        return m.add_tensor_const(x, p[f"{n}.weight"].reshape(xs), xs), xs
    if op == "add_mask":
        return m.add_tensor_const(x, mask_matrix(node, node.shape), xs), xs
    if op == "rope":
        cos, sin = rope_tables(xs[-2], xs[-1], a["head_dim"])
        d, hd = xs[-1], a["head_dim"]
        rot = np.zeros((d, d))  # x @ rot = rotate_half(x)
        for h0 in range(0, d, hd):
            half = hd // 2
            for i in range(half):
                rot[h0 + half + i, h0 + i] = -1.0
                rot[h0 + i, h0 + half + i] = 1.0
        xr = m.matmul(x, xs, m.const(rot), (d, d))
        return m.add(m.mul(x, m.const(cos), xs), m.mul(xr, m.const(sin), xs), xs), xs
    if op == "mean_tokens":
        s = xs[-2]
        return m.matmul(m.const(np.full((1, s), 1.0 / s)), (1, s), x, xs), (1, xs[-1])
    if op == "gather_rows":
        idx = list(a["indices"])
        rows = xs[-2]
        if len(idx) * rows > MAX_PLAIN_MATRIX:
            raise UnsupportedError(f"heir: token permutation needs a {len(idx)}x{rows} constant matrix")
        sel = np.zeros((len(idx), rows))
        sel[np.arange(len(idx)), idx] = 1.0
        return m.matmul(m.const(sel), (len(idx), rows), x, xs), out_shape
    if op == "reshape":
        return _reshape(m, x, xs, out_shape), out_shape
    raise UnsupportedError(f"heir: {op}")


def _pad(m: Mlir, x: str, xs: tuple[int, ...], pad: int) -> str:
    """Zero padding of the two spatial dimensions of a 1xCxHxW tensor."""
    zero = m.scalar(0.0)  # defined before the region that uses it
    padded = (xs[0], xs[1], xs[2] + 2 * pad, xs[3] + 2 * pad)
    name = m.fresh("pad")
    m.emit(f"{name} = tensor.pad {x} low[0, 0, {pad}, {pad}] high[0, 0, {pad}, {pad}] {{")
    m.emit("^bb0(%i0: index, %i1: index, %i2: index, %i3: index):")
    m.emit(f"  tensor.yield {zero} : f32")
    m.emit(f"}} : {ttype(xs)} to {ttype(padded)}")
    return name


def _reshape(m: Mlir, x: str, src: tuple[int, ...], dst: tuple[int, ...]) -> str:
    """collapse_shape / expand_shape between shapes (through a flat vector if needed)."""
    if src == dst:
        return x
    reassoc = _reassociation(src, dst) if len(src) > len(dst) else _reassociation(dst, src)
    if reassoc is None:
        flat = (int(np.prod(src)),)
        return _reshape(m, _reshape(m, x, src, flat), flat, dst)
    name = m.fresh("rs")
    op = "tensor.collapse_shape" if len(src) > len(dst) else "tensor.expand_shape"
    groups = "[" + ", ".join("[" + ", ".join(map(str, grp)) + "]" for grp in reassoc) + "]"
    if op == "tensor.collapse_shape":
        m.emit(f"{name} = {op} {x} {groups} : {ttype(src)} into {ttype(dst)}")
    else:
        m.emit(f"{name} = {op} {x} {groups} output_shape [{', '.join(map(str, dst))}] : {ttype(src)} into {ttype(dst)}")
    return name


def _reassociation(big: tuple[int, ...], small: tuple[int, ...]) -> list[list[int]] | None:
    """Group consecutive dims of `big` whose products give `small` (None if impossible)."""
    groups, i = [], 0
    for target in small:
        grp, prod = [], 1
        while i < len(big) and (prod < target or not grp):
            grp.append(i)
            prod *= big[i]
            i += 1
        while i < len(big) and big[i] == 1 and prod == target and len(groups) == len(small) - 1:
            grp.append(i)
            i += 1
        if prod != target:
            return None
        groups.append(grp)
    if i != len(big):
        return None
    return groups


def bind(spec: BenchSpec):
    """(emit_mlir, FUNC_NAME, INPUT_SHAPE, MIN_SLOT_COUNT) as the HEIR driver expects."""
    graph = build_graph(spec)
    unsupported = graph.ops() - SUPPORTED_OPS
    if unsupported:
        raise UnsupportedError(f"heir: no linalg lowering for {sorted(unsupported)}")
    func = spec.id
    largest = max(math.prod(n.shape) for n in graph.nodes)
    largest = max(largest, math.prod(graph.input_shape))
    min_slots = min(1 << max(4, math.ceil(math.log2(largest))), SLOT_CAP)

    def emit_mlir(weights: dict[str, np.ndarray]) -> str:
        return emit_graph(graph, weights, func)

    return emit_mlir, func, mlir_shape(graph.input_shape), min_slots
