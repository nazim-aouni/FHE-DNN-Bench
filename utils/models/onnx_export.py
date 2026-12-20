"""Shared model graph -> ONNX, for the compilers whose front end reads ONNX (ANT-ACE, HElayers).

Front ends accept different operator subsets, so the exporter takes an `OnnxPolicy`:
operators it may use, and which exact rewrites (fold BatchNorm, merge concatenated
convolutions, expand grouped convolutions) to apply first. Fixed-model activations are
written out as Mul/Add nodes with constant tensors, exactly as defined in
`activations.py`. Slices of vectors (and of matrix rows) become a Gemm with a 0/1
selection matrix, which is exact and needs no Slice operator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fhe_dnn_bench.models import activations as acts
from fhe_dnn_bench.models import transforms
from fhe_dnn_bench.models.ir import POLY_ACTS, Graph, Node
from fhe_dnn_bench.status import UnsupportedError

#: Graph ops the exporter can express at all.
EXPORTABLE = frozenset(
    {
        "conv2d",
        "dense",
        "batchnorm",
        "act",
        "avgpool",
        "global_avgpool",
        "flatten",
        "add",
        "mul",
        "dot",
        "slice",
        "concat",
    }
)


#: Cap on the selection-matrix entries used to express slices (keeps models < 256 MB).
MAX_SELECTION_FLOATS = 1 << 26


@dataclass(frozen=True)
class OnnxPolicy:
    name: str
    #: ONNX operator types the front end accepts.
    operators: frozenset[str]
    fold_batchnorm: bool = True
    expand_groups: bool = True
    #: Average pools with padding are rewritten as depthwise convolutions.
    padded_pool_as_conv: bool = True
    #: Activation constants as broadcast scalars (smaller files) instead of full tensors.
    scalar_constants: bool = False
    #: Every Conv gets a bias input (zeros when the layer has none). ANT-ACE's importer
    #: assumes Conv has three inputs (container.cxx:546 assertion otherwise).
    conv_bias: bool = False
    #: Average pools with kernel 1, stride 1 and no padding (an identity, e.g. the last
    #: layer of Orion's VGG-16) are left out. ANT-ACE only takes kernel = stride = 2 or 4.
    drop_identity_pools: bool = False
    opset: int = 13


class _Builder:
    def __init__(self) -> None:
        self.nodes: list = []
        self.inits: dict[str, np.ndarray] = {}
        self._filled: dict[tuple, str] = {}
        self._n = 0

    def fresh(self, base: str) -> str:
        self._n += 1
        return f"{base.replace('.', '_')}_{self._n}"

    def const(self, base: str, value: np.ndarray) -> str:
        arr = np.asarray(value, dtype=np.float32)
        # Constant-filled tensors (activation coefficients) are shared, not repeated.
        key = None
        if arr.size and np.all(arr == arr.flat[0]):
            key = (arr.shape, float(arr.flat[0]))
            if key in self._filled:
                return self._filled[key]
        name = self.fresh(base)
        self.inits[name] = arr
        if key is not None:
            self._filled[key] = name
        return name

    def node(self, op: str, inputs: list[str], base: str, **attrs) -> str:
        from onnx import helper

        out = self.fresh(base)
        self.nodes.append(helper.make_node(op, inputs, [out], name=out, **attrs))
        return out


class _OnnxOps:
    """Elementwise arithmetic on ONNX values of a fixed shape (constants as full tensors)."""

    def __init__(self, b: _Builder, shape: tuple[int, ...], base: str, scalar: bool) -> None:
        self.b, self.shape, self.base = b, (1,) if scalar else (1, *shape), base

    def mul(self, x, y):
        return self.b.node("Mul", [x, y], self.base)

    def mul_const(self, x, c):
        return self.b.node(
            "Mul", [x, self.b.const(f"{self.base}_c", np.full(self.shape, c))], self.base
        )

    def add(self, x, y):
        return self.b.node("Add", [x, y], self.base)

    def add_const(self, x, c):
        return self.b.node(
            "Add", [x, self.b.const(f"{self.base}_c", np.full(self.shape, c))], self.base
        )


def prepare(
    graph: Graph, params: dict[str, np.ndarray], policy: OnnxPolicy
) -> tuple[Graph, dict[str, np.ndarray]]:
    unsupported = graph.ops() - EXPORTABLE
    if unsupported:
        raise UnsupportedError(f"{policy.name}: no ONNX export for {sorted(unsupported)}")
    if "bootstrap" in graph.ops():
        raise UnsupportedError(f"{policy.name}: bootstrapping cannot be requested through ONNX")
    g, p = transforms.merge_concat_convs(graph, params)
    if policy.fold_batchnorm or "BatchNormalization" not in policy.operators:
        g, p = transforms.fold_batchnorm(g, p)
    if policy.padded_pool_as_conv:
        padded = [n for n in g.nodes if n.op == "avgpool" and n.attrs["padding"]]
        if padded:
            sub = transforms.pools_to_convs(g, p)
            # Only the padded pools are rewritten; keep the others as pools.
            keep = {n.name for n in g.nodes if n.op in ("avgpool", "global_avgpool")} - {
                n.name for n in padded
            }
            for n in sub[0].nodes:
                if n.name in keep:
                    orig = g.node(n.name)
                    n.op, n.attrs = orig.op, orig.attrs
                    sub[1].pop(f"{n.name}.weight", None)
            g, p = sub
    if policy.expand_groups:
        g, p = transforms.expand_groups(g, p)
    for n in g.nodes:
        if n.op == "concat" and len(n.shape) != 1:
            raise UnsupportedError(
                f"{policy.name}: channel concatenation that is not a merged convolution"
            )
    return g, p


def io_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    """ONNX tensor shape at the graph boundary: images NCHW, everything else (1, N)."""
    return (1, *shape) if len(shape) in (1, 3) else (1, int(np.prod(shape)))


def export(graph: Graph, params: dict[str, np.ndarray], policy: OnnxPolicy, path: Path) -> Path:
    """Write the ONNX model for `graph`; returns its path."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    g, p = prepare(graph, params, policy)
    b = _Builder()
    b.operators = policy.operators
    b.scalar_constants = policy.scalar_constants
    b.conv_bias = policy.conv_bias
    b.drop_identity_pools = policy.drop_identity_pools
    b.select_floats = 0
    in_shape = io_shape(g.input_shape)
    values: dict[str, str] = {g.input_name: "input"}
    #: Values whose ONNX tensor is flattened to (1, N) although the graph shape is 2-D.
    flat_input = len(g.input_shape) == 2

    def require(op: str) -> None:
        if op not in policy.operators:
            raise UnsupportedError(f"{policy.name}: needs ONNX operator {op}")

    for node in g.nodes:
        ins = [values[i] for i in node.inputs]
        values[node.name] = _emit(node, ins, g, p, b, require, flat_input)

    out_name = values[g.output]
    out_shape = io_shape(g.output_shape)
    producer = next((nd for nd in b.nodes if out_name in nd.output), None)
    consumed = any(out_name in nd.input for nd in b.nodes)
    if producer is not None and not consumed:
        producer.output[list(producer.output).index(out_name)] = "output"
    else:
        b.nodes.append(helper.make_node("Identity", [out_name], ["output"], name="output"))
    model = helper.make_model(
        helper.make_graph(
            b.nodes,
            g.name,
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, list(in_shape))],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, list(out_shape))],
            initializer=[numpy_helper.from_array(v, name=k) for k, v in b.inits.items()],
        ),
        opset_imports=[helper.make_opsetid("", policy.opset)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _emit(
    node: Node,
    ins: list[str],
    g: Graph,
    p: dict[str, np.ndarray],
    b: _Builder,
    require,
    flat_input: bool,
) -> str:
    a, n, op, x = node.attrs, node.name, node.op, ins[0]
    if op == "conv2d":
        require("Conv")
        inputs = [x, b.const(f"{n}.weight", p[f"{n}.weight"])]
        if a["bias"]:
            inputs.append(b.const(f"{n}.bias", p[f"{n}.bias"]))
        elif getattr(b, "conv_bias", False):
            out_ch = p[f"{n}.weight"].shape[0]
            inputs.append(b.const(f"{n}.bias", np.zeros(out_ch, dtype=np.float32)))
        k, pad = a["kernel"], a["padding"]
        return b.node(
            "Conv",
            inputs,
            n,
            kernel_shape=[k, k],
            strides=[a["stride"]] * 2,
            pads=[pad] * 4,
            group=a["groups"],
            dilations=[1, 1],
        )
    if op in ("dense", "dot"):
        require("Gemm")
        w = p[f"{n}.weight"].reshape(1, -1) if op == "dot" else p[f"{n}.weight"]
        inputs = [x, b.const(f"{n}.weight", w)]
        if op == "dense" and a["bias"]:
            inputs.append(b.const(f"{n}.bias", p[f"{n}.bias"]))
        return b.node("Gemm", inputs, n, transB=1)
    if op == "batchnorm":
        require("BatchNormalization")
        return b.node(
            "BatchNormalization",
            [x]
            + [
                b.const(f"{n}.{s}", p[f"{n}.{s}"])
                for s in ("weight", "bias", "running_mean", "running_var")
            ],
            n,
            epsilon=float(a["eps"]),
        )
    if op == "act":
        require("Mul")
        ops = _OnnxOps(b, node.shape, n, b.scalar_constants)
        kind = a["kind"]
        if kind == "square":
            return ops.mul(x, x)
        require("Add")
        coeffs = p.get(f"{n}.coeffs") if kind in POLY_ACTS else None
        return acts.activation(
            kind, x, ops, bound=float(p[f"{n}.bound"]), coeffs=coeffs, iterations=a["iterations"]
        )
    if op == "avgpool":
        k, pad = a["kernel"], a["padding"]
        if getattr(b, "drop_identity_pools", False) and k == 1 and a["stride"] == 1 and not pad:
            return x  # identity
        require("AveragePool")
        return b.node(
            "AveragePool",
            [x],
            n,
            kernel_shape=[k, k],
            strides=[a["stride"]] * 2,
            pads=[pad] * 4,
            count_include_pad=1,
        )
    if op == "global_avgpool":
        _, h, w = g.shape_of(node.inputs[0])
        if "GlobalAveragePool" not in b.operators:
            require("AveragePool")
            return b.node("AveragePool", [x], n, kernel_shape=[h, w], strides=[h, w])
        return b.node("GlobalAveragePool", [x], n)
    if op == "flatten":
        src = g.shape_of(node.inputs[0])
        if len(src) == 1 or (flat_input and node.inputs[0] == g.input_name):
            return x
        if len(src) == 2 and _is_flat(node.inputs[0], g, flat_input):
            return x
        require("Flatten")
        return b.node("Flatten", [x], n, axis=1)
    if op in ("add", "mul"):
        require(op.capitalize())
        return b.node(op.capitalize(), ins, n)
    if op == "slice":
        src = g.shape_of(node.inputs[0])
        if a["dim"] != 0 or len(src) > 2:
            raise UnsupportedError("ONNX export: slices of vectors and matrix rows only")
        require("Gemm")
        row = int(np.prod(src[1:])) if len(src) == 2 else 1
        numel = int(np.prod(src))
        b.select_floats += (a["stop"] - a["start"]) * row * numel
        if b.select_floats > MAX_SELECTION_FLOATS:
            raise UnsupportedError(
                "ONNX export: slicing needs dense 0/1 selection matrices (no Slice operator), "
                f"over {MAX_SELECTION_FLOATS:,} values for this model"
            )
        sel = np.zeros(((a["stop"] - a["start"]) * row, numel))
        sel[np.arange(sel.shape[0]), a["start"] * row + np.arange(sel.shape[0])] = 1.0
        return b.node("Gemm", [x, b.const(f"{n}.select", sel)], n, transB=1)
    if op == "concat":
        # Vectors only (prepare() rejects the rest): place each part with a 0/1 Gemm and add.
        require("Gemm")
        require("Add")
        total = node.shape[0]
        acc, offset = None, 0
        for name, value in zip(node.inputs, ins, strict=True):
            size = g.shape_of(name)[0]
            place = np.zeros((total, size))
            place[offset + np.arange(size), np.arange(size)] = 1.0
            part = b.node("Gemm", [value, b.const(f"{n}.place", place)], n, transB=1)
            acc = part if acc is None else b.node("Add", [acc, part], n)
            offset += size
        return acc
    raise UnsupportedError(f"ONNX export: {op}")


def _is_flat(name: str, g: Graph, flat_input: bool) -> bool:
    """A 2-D graph value produced by a row slice is already flat in ONNX."""
    if name == g.input_name:
        return flat_input
    node = g.node(name)
    return node.op == "slice"
