"""Shared model graph -> plain torch module, for Concrete ML's compile_torch_model.

Concrete ML quantizes the float module (post-training) and turns every univariate
chain (the fixed-model activation polynomials) into a table lookup. Layers keep the
graph's node names, with dots replaced by underscores.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from fhe_dnn_bench.models import activations as A
from fhe_dnn_bench.models import build_graph
from fhe_dnn_bench.models.ir import POLY_ACTS, Graph, Node
from fhe_dnn_bench.models.reference import mask_matrix, rope_tables
from fhe_dnn_bench.spec import BenchSpec


class TorchOps:
    def mul(self, a, b):
        return a * b

    def mul_const(self, a, c):
        return a * float(c)

    def add(self, a, b):
        return a + b

    def add_const(self, a, c):
        return a + float(c)


_OPS = TorchOps()


def _key(name: str) -> str:
    return name.replace(".", "_")


class GraphModule(nn.Module):
    """Evaluates a model graph on (batch, *input_shape) tensors."""

    def __init__(self, graph: Graph, params: dict[str, np.ndarray]) -> None:
        super().__init__()
        self.graph = graph
        self.layers = nn.ModuleDict()
        self.consts: dict[str, Any] = {}
        for node in graph.nodes:
            layer = self._layer(node, params)
            if layer is not None:
                self.layers[_key(node.name)] = layer
            for suffix in ("bound", "coeffs", "y0", "iters", "exp_r"):
                if f"{node.name}.{suffix}" in params:
                    self.consts[f"{node.name}.{suffix}"] = np.asarray(params[f"{node.name}.{suffix}"])
            if node.op == "add_param":
                self.register_buffer(f"p_{_key(node.name)}", _t(params[f"{node.name}.weight"]))
            if node.op == "add_mask":
                self.register_buffer(f"m_{_key(node.name)}", _t(mask_matrix(node, node.shape)))
            if node.op == "rope":
                cos, sin = rope_tables(node.shape[-2], node.shape[-1], node.attrs["head_dim"])
                self.register_buffer(f"cos_{_key(node.name)}", _t(cos))
                self.register_buffer(f"sin_{_key(node.name)}", _t(sin))
            if node.op in ("layernorm", "rmsnorm"):
                self.register_buffer(f"w_{_key(node.name)}", _t(params[f"{node.name}.weight"]))
                if node.op == "layernorm":
                    self.register_buffer(f"b_{_key(node.name)}", _t(params[f"{node.name}.bias"]))

    @staticmethod
    def _layer(node: Node, params: dict[str, np.ndarray]) -> nn.Module | None:
        a, n = node.attrs, node.name
        if node.op == "conv2d":
            layer = nn.Conv2d(a["in_channels"], a["out_channels"], a["kernel"], a["stride"],
                              a["padding"], groups=a["groups"], bias=a["bias"])
        elif node.op in ("dense", "seq_dense"):
            layer = nn.Linear(a["in_features"], a["out_features"], bias=a["bias"])
        elif node.op == "batchnorm":
            layer = (nn.BatchNorm2d if len(node.shape) == 3 else nn.BatchNorm1d)(a["channels"], eps=a["eps"])
        elif node.op == "dot":
            layer = nn.Linear(a["size"], 1, bias=False)
            layer.weight.data = _t(params[f"{n}.weight"]).reshape(1, -1)
            return layer
        elif node.op == "avgpool":
            return nn.AvgPool2d(a["kernel"], a["stride"], a["padding"])
        else:
            return None
        state = {k.split(".")[-1]: _t(v) for k, v in params.items() if k.rsplit(".", 1)[0] == n}
        layer.load_state_dict(state, strict=False)
        return layer

    def _c(self, node: Node, suffix: str) -> Any:
        return self.consts[f"{node.name}.{suffix}"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = {self.graph.input_name: x}
        for node in self.graph.nodes:
            ins = [values[i] for i in node.inputs]
            values[node.name] = self._eval(node, ins)
        return values[self.graph.output]

    def _eval(self, node: Node, ins: list[torch.Tensor]) -> torch.Tensor:
        a, op, x, k = node.attrs, node.op, ins[0], _key(node.name)
        if k in self.layers:
            return self.layers[k](x)
        if op == "act":
            if a["kind"] == "square":
                return x * x
            coeffs = self._c(node, "coeffs") if a["kind"] in POLY_ACTS else None
            return A.activation(a["kind"], x, _OPS, bound=float(self._c(node, "bound")),
                                coeffs=coeffs, iterations=a["iterations"])
        if op == "global_avgpool":
            return torch.mean(x, dim=(2, 3), keepdim=True)
        if op == "flatten":
            return x.reshape(x.shape[0], -1)
        if op == "add":
            return ins[0] + ins[1]
        if op == "mul":
            return ins[0] * ins[1]
        if op == "scale":
            y = x * float(a["factor"])
            return y + float(a["offset"]) if a["offset"] else y
        if op == "bootstrap":
            return x
        if op == "matmul":
            return torch.matmul(ins[0], ins[1])
        if op == "transpose":
            return x.transpose(-1, -2)
        if op == "reshape":
            return x.reshape(x.shape[0], *a["shape"])
        if op == "slice":
            return torch.narrow(x, a["dim"] + 1, a["start"], a["stop"] - a["start"])
        if op == "concat":
            return torch.cat(ins, dim=a["dim"] + 1)
        if op == "gather_rows":
            return x[..., list(a["indices"]), :]
        if op == "add_param":
            return x + getattr(self, f"p_{k}")
        if op == "add_mask":
            return x + getattr(self, f"m_{k}")
        if op == "rope":
            return x * getattr(self, f"cos_{k}") + _rotate_half(x, a["head_dim"]) * getattr(self, f"sin_{k}")
        if op == "mean_tokens":
            return torch.mean(x, dim=-2)
        if op == "softmax":
            e = A.exp_shifted(x, float(self._c(node, "bound")), int(self._c(node, "exp_r")), _OPS)
            s = torch.sum(e, dim=-1, keepdim=True)
            return e * A.newton_inverse(s, float(self._c(node, "y0")), _OPS, int(self._c(node, "iters")))
        if op in ("layernorm", "rmsnorm"):
            d = x.shape[-1]
            c = x - torch.sum(x, dim=-1, keepdim=True) / d if op == "layernorm" else x
            v = torch.sum(c * c, dim=-1, keepdim=True) / d + a["eps"]
            inv = A.newton_inv_sqrt(v, float(self._c(node, "y0")), _OPS, int(self._c(node, "iters")))
            y = c * inv * getattr(self, f"w_{k}")
            return y + getattr(self, f"b_{k}") if op == "layernorm" else y
        raise NotImplementedError(op)


def _rotate_half(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    shp = x.shape
    h = x.reshape(*shp[:-1], shp[-1] // head_dim, 2, head_dim // 2)
    return torch.cat([-h[..., 1:2, :], h[..., 0:1, :]], dim=-2).reshape(shp)


def _t(v: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.asarray(v), dtype=torch.float32)


def bind(spec: BenchSpec):
    """(build, to_input) for one spec, as the Concrete ML driver expects."""
    graph = build_graph(spec)

    def build(weights: dict[str, np.ndarray]) -> GraphModule:
        return GraphModule(graph, weights).eval()

    def to_input(sample: np.ndarray) -> np.ndarray:
        return np.asarray(sample, dtype=np.float32).reshape(1, *graph.input_shape)

    return build, to_input
