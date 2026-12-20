"""A small, framework-neutral model graph shared by every compiler implementation.

A benchmark's architecture is built once as a `Graph` (see `zoo.py`). Each compiler's
emitter translates the same graph into its own front end, so every compiler runs
exactly the same function with the same parameters (fixed-model track).

Tensors carry no batch dimension: images are (C, H, W), vectors (N,), sequences
(S, D). Parameter names follow PyTorch's state_dict conventions
(`<node>.weight`, `<node>.bias`, `<node>.running_mean`, ...).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

Shape = tuple[int, ...]

#: Operations and the attributes each one uses.
OPS: dict[str, tuple[str, ...]] = {
    "conv2d": ("in_channels", "out_channels", "kernel", "stride", "padding", "groups", "bias"),
    "dense": ("in_features", "out_features", "bias"),
    "seq_dense": ("in_features", "out_features", "bias"),  # rowwise on (S, D)
    "batchnorm": ("channels", "eps"),
    "act": ("kind", "iterations"),
    "avgpool": ("kernel", "stride", "padding"),
    "global_avgpool": (),
    "flatten": (),
    "add": (),
    "mul": (),
    "dot": ("size",),
    "matmul": (),  # (..., M, K) x (..., K, N), both operands encrypted
    "transpose": (),  # swaps the last two dimensions
    "scale": ("factor", "offset"),  # x * factor + offset, public scalars
    "bootstrap": (),  # identity that forces one bootstrapping (kernel benchmark)
    "reshape": ("shape",),
    "gather_rows": (
        "indices",
    ),  # x[indices] along dim -2 of (..., S, D): a fixed permutation/selection
    "add_param": (),  # x + P, P a parameter of x's shape (e.g. position embeddings)
    "add_mask": ("kind", "regions"),  # scores + M: causal, or -100 across shifted-window regions
    "rope": ("head_dim",),  # rotary position embedding on (S, D), per head of head_dim
    "mean_tokens": (),  # (S, D) -> (D,)
    "softmax": (),  # rowwise on (S, N); see activations.py
    "layernorm": ("eps",),  # rowwise on (S, D), with weight and bias
    "rmsnorm": ("eps",),  # rowwise on (S, D), with weight
    "slice": ("dim", "start", "stop"),
    "concat": ("dim",),
}

#: Activation kinds evaluated as a polynomial in u = x / bound (see activations.py).
#: "cheb" and "orion_relu" carry Orion's own approximations (Chebyshev basis, packed in
#: the coeffs parameter; see activations.py and orion_graph.py).
POLY_ACTS = frozenset({"poly", "silu", "sigmoid", "gelu", "tanh", "cheb", "orion_relu"})
ACT_KINDS = POLY_ACTS | {"square", "relu"}


@dataclass(frozen=True)
class Param:
    name: str
    shape: Shape
    #: How the generator initializes it: weight | bias | bn_weight | bn_bias | bn_mean |
    #: bn_var | ones | zeros | derived (computed by calibration, not drawn).
    init: str
    fan_in: int = 1


@dataclass
class Node:
    name: str
    op: str
    inputs: tuple[str, ...]
    attrs: dict[str, Any] = field(default_factory=dict)
    shape: Shape = ()

    def params(self) -> list[Param]:
        a = self.attrs
        if self.op == "conv2d":
            fan_in = a["in_channels"] // a["groups"] * a["kernel"] ** 2
            out = [
                Param(
                    f"{self.name}.weight",
                    (a["out_channels"], a["in_channels"] // a["groups"], a["kernel"], a["kernel"]),
                    "weight",
                    fan_in,
                )
            ]
            if a["bias"]:
                out.append(Param(f"{self.name}.bias", (a["out_channels"],), "bias", fan_in))
            return out
        if self.op in ("dense", "seq_dense"):
            fan_in = a["in_features"]
            out = [
                Param(
                    f"{self.name}.weight", (a["out_features"], a["in_features"]), "weight", fan_in
                )
            ]
            if a["bias"]:
                out.append(Param(f"{self.name}.bias", (a["out_features"],), "bias", fan_in))
            return out
        if self.op == "dot":
            return [Param(f"{self.name}.weight", (a["size"],), "weight", a["size"])]
        if self.op == "add_param":
            return [Param(f"{self.name}.weight", self.shape, "embedding")]
        if self.op == "batchnorm":
            c = (a["channels"],)
            return [
                Param(f"{self.name}.weight", c, "bn_weight"),
                Param(f"{self.name}.bias", c, "bn_bias"),
                Param(f"{self.name}.running_mean", c, "derived"),
                Param(f"{self.name}.running_var", c, "derived"),
            ]
        if self.op == "layernorm":
            d = (self.shape[-1],)
            return [
                Param(f"{self.name}.weight", d, "bn_weight"),
                Param(f"{self.name}.bias", d, "bn_bias"),
                Param(f"{self.name}.y0", (), "derived"),
                Param(f"{self.name}.iters", (), "derived"),
            ]
        if self.op == "rmsnorm":
            d = (self.shape[-1],)
            return [
                Param(f"{self.name}.weight", d, "bn_weight"),
                Param(f"{self.name}.y0", (), "derived"),
                Param(f"{self.name}.iters", (), "derived"),
            ]
        if self.op == "softmax":
            return [
                Param(f"{self.name}.bound", (), "derived"),
                Param(f"{self.name}.exp_r", (), "derived"),
                Param(f"{self.name}.y0", (), "derived"),
                Param(f"{self.name}.iters", (), "derived"),
            ]
        if self.op == "act" and a["kind"] != "square":
            out = [Param(f"{self.name}.bound", (), "derived")]
            if a["kind"] in POLY_ACTS:
                out.append(Param(f"{self.name}.coeffs", (a["degree"] + 1,), "derived"))
            return out
        return []


@dataclass
class Graph:
    """Nodes in topological order; the last node is the output."""

    name: str
    input_shape: Shape
    nodes: list[Node] = field(default_factory=list)
    input_name: str = "input"

    # -- construction ----------------------------------------------------------

    def shape_of(self, ref: str) -> Shape:
        if ref == self.input_name:
            return self.input_shape
        return self.node(ref).shape

    def node(self, name: str) -> Node:
        for n in self.nodes:
            if n.name == name:
                return n
        raise KeyError(name)

    def add(self, name: str, op: str, inputs: str | tuple[str, ...], **attrs: Any) -> str:
        if op not in OPS:
            raise ValueError(f"unknown op {op}")
        if any(n.name == name for n in self.nodes):
            raise ValueError(f"duplicate node name {name}")
        ins = (inputs,) if isinstance(inputs, str) else tuple(inputs)
        node = Node(name, op, ins, attrs)
        node.shape = infer_shape(node, [self.shape_of(i) for i in ins])
        self.nodes.append(node)
        return name

    # -- queries ----------------------------------------------------------------

    @property
    def output(self) -> str:
        return self.nodes[-1].name

    @property
    def output_shape(self) -> Shape:
        return self.nodes[-1].shape

    def params(self) -> list[Param]:
        return [p for n in self.nodes for p in n.params()]

    def ops(self) -> set[str]:
        return {n.op for n in self.nodes}

    def act_kinds(self) -> set[str]:
        return {n.attrs["kind"] for n in self.nodes if n.op == "act"}

    def users(self, name: str) -> list[Node]:
        return [n for n in self.nodes if name in n.inputs]

    def summary(self) -> str:
        lines = [f"{self.name}: input {self.input_shape}"]
        for n in self.nodes:
            lines.append(f"  {n.name:<28} {n.op:<14} {n.inputs} -> {n.shape}")
        return "\n".join(lines)


def _conv_out(size: int, kernel: int, stride: int, padding: int) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def infer_shape(node: Node, shapes: list[Shape]) -> Shape:
    a, op = node.attrs, node.op
    x = shapes[0]
    if op == "conv2d":
        a.setdefault("stride", 1)
        a.setdefault("padding", 0)
        a.setdefault("groups", 1)
        a.setdefault("bias", True)
        if x[0] != a["in_channels"]:
            raise ValueError(f"{node.name}: {x[0]} channels in, expected {a['in_channels']}")
        if a["in_channels"] % a["groups"] or a["out_channels"] % a["groups"]:
            raise ValueError(f"{node.name}: channels not divisible by groups")
        h = _conv_out(x[1], a["kernel"], a["stride"], a["padding"])
        w = _conv_out(x[2], a["kernel"], a["stride"], a["padding"])
        return (a["out_channels"], h, w)
    if op in ("dense", "seq_dense"):
        a.setdefault("bias", True)
        if x[-1] != a["in_features"] or (op == "dense" and len(x) != 1):
            raise ValueError(
                f"{node.name}: input {x} does not match in_features {a['in_features']}"
            )
        return (*x[:-1], a["out_features"])
    if op == "batchnorm":
        a.setdefault("eps", 1e-5)
        if x[0] != a["channels"]:
            raise ValueError(f"{node.name}: {x[0]} channels, expected {a['channels']}")
        return x
    if op == "act":
        if a["kind"] not in ACT_KINDS:
            raise ValueError(f"{node.name}: unknown activation {a['kind']}")
        a.setdefault("iterations", 0)
        a.setdefault("degree", 0)
        return x
    if op == "avgpool":
        a.setdefault("stride", a["kernel"])
        a.setdefault("padding", 0)
        return (
            x[0],
            _conv_out(x[1], a["kernel"], a["stride"], a["padding"]),
            _conv_out(x[2], a["kernel"], a["stride"], a["padding"]),
        )
    if op == "global_avgpool":
        return (x[0], 1, 1)
    if op == "flatten":
        return (math.prod(x),)
    if op in ("add", "mul"):
        if shapes[0] != shapes[1]:
            raise ValueError(f"{node.name}: operand shapes {shapes[0]} and {shapes[1]} differ")
        return x
    if op == "dot":
        if x != (a["size"],):
            raise ValueError(f"{node.name}: input {x}, expected ({a['size']},)")
        return (1,)
    if op == "matmul":
        sa, sb = shapes
        if sa[-1] != sb[-2] or sa[:-2] != sb[:-2]:
            raise ValueError(f"{node.name}: cannot multiply {sa} by {sb}")
        return (*sa[:-1], sb[-1])
    if op == "transpose":
        return (*x[:-2], x[-1], x[-2])
    if op == "scale":
        a.setdefault("offset", 0.0)
        return x
    if op == "bootstrap" or op == "add_param":
        return x
    if op == "reshape":
        shape = tuple(a["shape"])
        if math.prod(shape) != math.prod(x):
            raise ValueError(f"{node.name}: cannot reshape {x} to {shape}")
        return shape
    if op in ("add_mask", "rope"):
        return x
    if op == "mean_tokens":
        return (x[-1],)
    if op == "gather_rows":
        return (*x[:-2], len(a["indices"]), x[-1])
    if op in ("softmax", "layernorm", "rmsnorm"):
        a.setdefault("eps", 1e-5)
        return x
    if op == "slice":
        dim = a["dim"]
        out = list(x)
        out[dim] = a["stop"] - a["start"]
        return tuple(out)
    if op == "concat":
        dim = a["dim"]
        out = list(shapes[0])
        out[dim] = sum(s[dim] for s in shapes)
        return tuple(out)
    raise ValueError(op)
