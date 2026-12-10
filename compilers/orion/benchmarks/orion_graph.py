"""Shared model graph -> Orion network (orion.nn), following orion/models/*.py.

Layers map one to one onto Orion modules (Conv2d, Linear, BatchNorm, AvgPool2d, Add,
Mult, Flatten, Extract). Fixed-model activations are built from Orion's own
polynomial module (`on.Activation`, coefficients highest degree first) and Mult/Add,
so the network computes exactly the shared reference function:
* square -> on.Quad
* relu   -> 0.5 x (1 + f(...f(x / B)...)) with f the degree-7 sign polynomial
* silu, gelu, sigmoid, tanh, poly -> on.Activation on x / B
Channel concatenations of convolutions are merged into one convolution first.

Orion has no sequence-level layers (rowwise Linear, LayerNorm, softmax, ciphertext
matrix products), so transformers and logistic-regression training are refused.
"""

from __future__ import annotations

import math

import numpy as np
import orion.nn as on
import torch
from torch import nn

from fhe_dnn_bench.models import activations as A
from fhe_dnn_bench.models import build_graph, transforms
from fhe_dnn_bench.models.ir import POLY_ACTS, Graph, Node
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.status import UnsupportedError

SUPPORTED_OPS = frozenset(
    {"conv2d", "dense", "batchnorm", "act", "avgpool", "global_avgpool", "flatten", "add", "mul",
     "dot", "slice", "concat", "bootstrap"}
)


def _key(name: str) -> str:
    return name.replace(".", "_")


class PolyAct(on.Module):
    """p(x / B) with on.Activation (Horner order: highest degree first)."""

    def __init__(self, coeffs: np.ndarray, bound: float) -> None:
        super().__init__()
        self.inv_bound = 1.0 / float(bound)
        self.pre = on.Mult()
        self.poly = on.Activation([float(c) for c in np.asarray(coeffs)[::-1]])

    def forward(self, x):
        return self.poly(self.pre(x, self.inv_bound))


class CompositeReLU(on.Module):
    """0.5 x + 0.5 x s, s = f o ... o f (x / B) (fhe_dnn_bench.models.activations)."""

    def __init__(self, bound: float, iterations: int) -> None:
        super().__init__()
        self.inv_bound = 1.0 / float(bound)
        self.pre = on.Mult()
        self.signs = nn.ModuleList(
            [on.Activation([float(c) for c in A.SIGN_POLY[::-1]]) for _ in range(iterations)]
        )
        self.halve = on.Mult()
        self.prod = on.Mult()
        self.add = on.Add()

    def forward(self, x):
        s = self.pre(x, self.inv_bound)
        for f in self.signs:
            s = f(s)
        h = self.halve(x, 0.5)
        return self.add(h, self.prod(h, s))


class ForceBootstrap(on.Module):
    """Identity that bootstraps its input once (the bootstrap kernel benchmark)."""

    def __init__(self) -> None:
        super().__init__()
        self.set_depth(0)

    def compile(self):
        numel = self.fhe_input_shape.numel()
        slots = min(2 ** math.ceil(math.log2(numel)), self.scheme.params.get_slots())
        self.scheme.bootstrapper.generate_bootstrapper(slots)

    def forward(self, x):
        return x.bootstrap() if self.he_mode else x


class Selection(on.Module):
    """Fixed 0/1 linear map (concatenation of vectors, as in orion/models/helrm.py)."""

    def __init__(self, in_features: int, out_features: int, offset: int) -> None:
        super().__init__()
        self.linear = on.Linear(in_features, out_features, bias=False)
        w = torch.zeros(out_features, in_features)
        w[offset : offset + in_features, :] = torch.eye(in_features)
        self.linear.weight.data = w

    def forward(self, x):
        return self.linear(x)


class GraphNet(on.Module):
    def __init__(self, graph: Graph, params: dict[str, np.ndarray]) -> None:
        super().__init__()
        self.graph = graph
        self.layers = nn.ModuleDict()
        self.flat: set[str] = set()  # names of values already flattened to 1-D
        for node in graph.nodes:
            self._add(node, params)

    def _add(self, node: Node, p: dict[str, np.ndarray]) -> None:
        a, n, k = node.attrs, node.name, _key(node.name)
        op = node.op
        if op == "conv2d":
            m = on.Conv2d(a["in_channels"], a["out_channels"], a["kernel"], a["stride"], a["padding"],
                          groups=a["groups"], bias=a["bias"])
        elif op == "dense":
            m = on.Linear(a["in_features"], a["out_features"], bias=a["bias"])
        elif op == "dot":
            m = on.Linear(a["size"], 1, bias=False)
            m.weight.data = torch.tensor(p[f"{n}.weight"], dtype=torch.float32).reshape(1, -1)
            self.layers[k] = m
            return
        elif op == "batchnorm":
            m = (on.BatchNorm2d if len(node.shape) == 3 else on.BatchNorm1d)(a["channels"], eps=a["eps"])
        elif op == "act":
            kind = a["kind"]
            if kind == "square":
                m = on.Quad()
            elif kind == "relu":
                m = CompositeReLU(float(p[f"{n}.bound"]), a["iterations"])
            elif kind in POLY_ACTS:
                m = PolyAct(p[f"{n}.coeffs"], float(p[f"{n}.bound"]))
            else:
                raise UnsupportedError(f"orion: activation {kind}")
            self.layers[k] = m
            return
        elif op == "avgpool":
            m = on.AvgPool2d(a["kernel"], a["stride"], a["padding"])
        elif op == "global_avgpool":
            m = on.AdaptiveAvgPool2d((1, 1))
        elif op == "flatten":
            if node.inputs[0] in self.flat:  # already 1-D after an Extract
                self.flat.add(n)
                self.layers[k] = nn.Identity()
                return
            m = on.Flatten()
        elif op == "add":
            m = on.Add()
        elif op == "mul":
            m = on.Mult()
        elif op == "bootstrap":
            m = ForceBootstrap()
        elif op == "slice":
            src = self.graph.shape_of(node.inputs[0])
            if a["dim"] != 0 or len(src) > 2:
                raise UnsupportedError("orion: slices are supported on vectors and matrix rows only")
            row = int(np.prod(src[1:])) if len(src) == 2 else 1
            numel = int(np.prod(src))
            self.layers[k] = nn.ModuleDict(
                {
                    "flatten": on.Flatten(),
                    "extract": on.Extract(numel, (a["stop"] - a["start"]) * row, a["start"] * row),
                }
            )
            self.flat.add(n)
            return
        elif op == "concat":
            if len(node.shape) != 1:
                raise UnsupportedError("orion: concatenation is supported on vectors only")
            sizes = [self.graph.shape_of(i)[0] for i in node.inputs]
            offsets = np.cumsum([0, *sizes[:-1]])
            self.layers[k] = nn.ModuleList(
                [Selection(sz, node.shape[0], int(off)) for sz, off in zip(sizes, offsets)]
                + [on.Add() for _ in sizes[1:]]
            )
            return
        else:
            raise UnsupportedError(f"orion: no Orion layer for '{op}'")
        state = {key.rsplit(".", 1)[1]: torch.tensor(v, dtype=torch.float32)
                 for key, v in p.items() if key.rsplit(".", 1)[0] == n}
        if state:
            m.load_state_dict(state, strict=False)
        self.layers[k] = m

    def forward(self, x):
        values = {self.graph.input_name: x}
        for node in self.graph.nodes:
            ins = [values[i] for i in node.inputs]
            m = self.layers[_key(node.name)]
            if node.op == "slice":
                values[node.name] = m["extract"](m["flatten"](ins[0]))
            elif node.op == "concat":
                n_in = len(ins)
                parts = [m[i](ins[i]) for i in range(n_in)]
                acc = parts[0]
                for j, part in enumerate(parts[1:]):
                    acc = m[n_in + j](acc, part)
                values[node.name] = acc
            elif node.op in ("add", "mul"):
                values[node.name] = m(ins[0], ins[1])
            else:
                values[node.name] = m(ins[0])
        return values[self.graph.output]


def prepare(spec: BenchSpec) -> Graph:
    graph = build_graph(spec)
    unsupported = graph.ops() - SUPPORTED_OPS - {"concat"}
    if unsupported:
        raise UnsupportedError(f"orion: no Orion layers for {sorted(unsupported)}")
    return graph


def bind(spec: BenchSpec):
    """(build, to_input) as the Orion driver expects."""
    graph = prepare(spec)

    def build(weights: dict[str, np.ndarray]) -> GraphNet:
        g, p = transforms.merge_concat_convs(graph, weights)
        if any(n.op == "concat" and len(n.shape) != 1 for n in g.nodes):
            raise UnsupportedError("orion: channel concatenation that is not a merged convolution")
        net = GraphNet(g, p)
        net.eval()
        return net

    def to_input(sample: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.asarray(sample), dtype=torch.float32).reshape(1, *graph.input_shape)

    return build, to_input
