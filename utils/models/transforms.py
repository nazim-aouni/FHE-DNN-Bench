"""Exact graph rewrites for front ends that lack an operation.

Every rewrite preserves the function computed (up to float rounding), so a rewritten
graph still matches the shared reference. Each takes and returns (graph, params) and
never mutates its inputs.
"""

from __future__ import annotations

import copy

import numpy as np

from fhe_dnn_bench.models.ir import Graph, Node


def _clone(graph: Graph, params: dict[str, np.ndarray]) -> tuple[Graph, dict[str, np.ndarray]]:
    return copy.deepcopy(graph), dict(params)


def _replace_uses(graph: Graph, old: str, new: str) -> None:
    for n in graph.nodes:
        n.inputs = tuple(new if i == old else i for i in n.inputs)


def _bn_affine(node: Node, params: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    n, eps = node.name, node.attrs["eps"]
    scale = params[f"{n}.weight"] / np.sqrt(params[f"{n}.running_var"] + eps)
    shift = params[f"{n}.bias"] - params[f"{n}.running_mean"] * scale
    return scale, shift


def _fold_into(
    producer: Node,
    params: dict[str, np.ndarray],
    scale: np.ndarray,
    shift: np.ndarray,
    channels: slice = slice(None),
) -> None:
    """Scale output channels `channels` of a conv/dense producer and add shift to its bias."""
    w = params[f"{producer.name}.weight"].copy()
    w[channels] *= scale.reshape((-1,) + (1,) * (w.ndim - 1))
    params[f"{producer.name}.weight"] = w
    bias_key = f"{producer.name}.bias"
    out_ch = w.shape[0]
    bias = params.get(bias_key, np.zeros(out_ch)).copy()
    bias[channels] = bias[channels] * scale + shift
    params[bias_key] = bias
    producer.attrs["bias"] = True


def fold_batchnorm(
    graph: Graph, params: dict[str, np.ndarray]
) -> tuple[Graph, dict[str, np.ndarray]]:
    """Fold each BatchNorm into the conv/dense (or concat of convs) that feeds only it.

    A BatchNorm that cannot be folded becomes a depthwise 1x1 convolution (images) or a
    diagonal dense layer (vectors) with the same affine map.
    """
    g, p = _clone(graph, params)
    for bn in [n for n in g.nodes if n.op == "batchnorm"]:
        scale, shift = _bn_affine(bn, p)
        src = bn.inputs[0]
        producer = None if src == g.input_name else g.node(src)
        sole_user = len(g.users(src)) == 1
        if producer is not None and sole_user and producer.op in ("conv2d", "dense"):
            _fold_into(producer, p, scale, shift)
        elif (
            producer is not None
            and sole_user
            and producer.op == "concat"
            and producer.attrs["dim"] == 0
            and all(g.node(i).op == "conv2d" and len(g.users(i)) == 1 for i in producer.inputs)
        ):
            start = 0
            for i in producer.inputs:
                conv = g.node(i)
                c = conv.attrs["out_channels"]
                _fold_into(conv, p, scale[start : start + c], shift[start : start + c])
                start += c
        else:
            # Affine layer standing in for the BatchNorm.
            if len(bn.shape) == 3:
                c = bn.shape[0]
                bn.op = "conv2d"
                bn.attrs = {
                    "in_channels": c,
                    "out_channels": c,
                    "kernel": 1,
                    "stride": 1,
                    "padding": 0,
                    "groups": c,
                    "bias": True,
                }
                p[f"{bn.name}.weight"] = scale.reshape(c, 1, 1, 1)
            else:
                c = bn.shape[0]
                bn.op = "dense"
                bn.attrs = {"in_features": c, "out_features": c, "bias": True}
                p[f"{bn.name}.weight"] = np.diag(scale)
            p[f"{bn.name}.bias"] = shift
            for suffix in ("running_mean", "running_var"):
                p.pop(f"{bn.name}.{suffix}", None)
            continue
        _replace_uses(g, bn.name, src)
        g.nodes.remove(bn)
        for suffix in ("weight", "bias", "running_mean", "running_var"):
            p.pop(f"{bn.name}.{suffix}", None)
    return g, p


def merge_concat_convs(
    graph: Graph, params: dict[str, np.ndarray]
) -> tuple[Graph, dict[str, np.ndarray]]:
    """Channel concat of 'same'-padded convs of one input becomes one conv (kernels centred)."""
    g, p = _clone(graph, params)
    for cat in [
        n for n in g.nodes if n.op == "concat" and n.attrs["dim"] == 0 and len(n.shape) == 3
    ]:
        convs = [g.node(i) for i in cat.inputs]
        if not all(c.op == "conv2d" and len(g.users(c.name)) == 1 for c in convs):
            continue
        src = {c.inputs[0] for c in convs}
        strides = {c.attrs["stride"] for c in convs}
        same = all(
            c.attrs["padding"] == (c.attrs["kernel"] - 1) // 2
            and c.attrs["kernel"] % 2 == 1
            and c.attrs["groups"] == 1
            for c in convs
        )
        if len(src) != 1 or len(strides) != 1 or not same:
            continue
        k = max(c.attrs["kernel"] for c in convs)
        cin = convs[0].attrs["in_channels"]
        weights, biases = [], []
        for c in convs:
            w = p[f"{c.name}.weight"]
            off = (k - c.attrs["kernel"]) // 2
            full = np.zeros((w.shape[0], cin, k, k))
            full[:, :, off : off + w.shape[2], off : off + w.shape[3]] = w
            weights.append(full)
            biases.append(p.get(f"{c.name}.bias", np.zeros(w.shape[0])))
            for suffix in ("weight", "bias"):
                p.pop(f"{c.name}.{suffix}", None)
        bias = any(c.attrs["bias"] for c in convs)
        cat.op = "conv2d"
        cat.inputs = (src.pop(),)
        cat.attrs = {
            "in_channels": cin,
            "out_channels": sum(w.shape[0] for w in weights),
            "kernel": k,
            "stride": strides.pop(),
            "padding": (k - 1) // 2,
            "groups": 1,
            "bias": bias,
        }
        p[f"{cat.name}.weight"] = np.concatenate(weights)
        if bias:
            p[f"{cat.name}.bias"] = np.concatenate(biases)
        for c in convs:
            g.nodes.remove(c)
    return g, p


def expand_groups(
    graph: Graph, params: dict[str, np.ndarray]
) -> tuple[Graph, dict[str, np.ndarray]]:
    """Grouped (e.g. depthwise) convolutions become dense convolutions with zero blocks."""
    g, p = _clone(graph, params)
    for conv in [n for n in g.nodes if n.op == "conv2d" and n.attrs["groups"] > 1]:
        a = conv.attrs
        groups, cin, cout = a["groups"], a["in_channels"], a["out_channels"]
        w = p[f"{conv.name}.weight"]
        full = np.zeros((cout, cin, a["kernel"], a["kernel"]))
        cg_in, cg_out = cin // groups, cout // groups
        for gi in range(groups):
            full[gi * cg_out : (gi + 1) * cg_out, gi * cg_in : (gi + 1) * cg_in] = w[
                gi * cg_out : (gi + 1) * cg_out
            ]
        p[f"{conv.name}.weight"] = full
        a["groups"] = 1
    return g, p


def pools_to_convs(
    graph: Graph, params: dict[str, np.ndarray], expand: bool = False
) -> tuple[Graph, dict[str, np.ndarray]]:
    """Average pools become depthwise convolutions with weights 1/k^2 (dense if expand)."""
    g, p = _clone(graph, params)
    for pool in [n for n in g.nodes if n.op in ("avgpool", "global_avgpool")]:
        c, h, _ = g.shape_of(pool.inputs[0])
        if pool.op == "global_avgpool":
            k, s, pad = h, h, 0
        else:
            k, s, pad = pool.attrs["kernel"], pool.attrs["stride"], pool.attrs["padding"]
        pool.op = "conv2d"
        pool.attrs = {
            "in_channels": c,
            "out_channels": c,
            "kernel": k,
            "stride": s,
            "padding": pad,
            "groups": c,
            "bias": False,
        }
        p[f"{pool.name}.weight"] = np.full((c, 1, k, k), 1.0 / (k * k))
    if expand:
        return expand_groups(g, p)
    return g, p


def flatten_to_vectors(graph: Graph) -> bool:
    """True if every op after the first flatten works on vectors (for 1-D front ends)."""
    seen = False
    for n in graph.nodes:
        if n.op == "flatten":
            seen = True
        elif seen and len(n.shape) != 1:
            return False
    return True
