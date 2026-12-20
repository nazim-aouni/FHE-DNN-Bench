#!/usr/bin/env python3
"""Build Orbit's input program for one network with DaCapo's (Hecate's) Python front end.

Orbit compiles MLIR in the "earth" dialect traced by DaCapo's front end, written with the
multiplexed-packing helpers of `poly.MPCB` (as Orbit's own benchmarks under
frontend/dacapo_patch/benchmarks are). This script writes that program for a network
given as the framework's shared model graph (BatchNorm already folded), so Orbit runs
the same network, weights and activation polynomials as every other compiler.

It runs inside the DaCapo front-end environment (hecate + poly, HECATE set) and needs
only NumPy, PyTorch and einops besides; the driver passes the network as an .npz:
  graph_json  the graph (see fhe_dnn_bench/models/ir.py), BatchNorm folded
  p/<name>    its parameters

Modes:
  trace   trace the program: <out>/<name>.mlir (comments propagated, as Orbit's
          gen_all_mlirs.sh does) and <out>/<name>_hecate.cst (plaintext constants)
  input   write the packed input vectors: <out>/inputs/input<i>.txt
  plain   evaluate the same program on unencrypted tensors (slot-exact emulation of the
          traced arithmetic) and print the outputs as JSON, to check the translation

Values in the program are scaled by 1/32 (MPCB's `bb`): inputs and biases are divided
by 32 and outputs multiplied back. Activations are therefore evaluated as f(32 u) / 32.

Supported (what MPCB's packing provides): 'same'-padded convolutions (stride 1 or 2,
depthwise included), 2x2 average pools (larger power-of-two pools are split into 2x2
steps), global average pooling, residual additions, dense layers after pooling, and the
activations x^2, Orion's SiLU (Chebyshev) and Orion's ReLU (composite sign). Feature
maps must have power-of-two sides.
"""

# ruff: noqa: N803, N806  (MPCB naming: A, U, W, R)
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

BB = 32.0


class UnsupportedNetError(Exception):
    pass


# -- network ---------------------------------------------------------------------------


def load_net(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as npz:
        graph = json.loads(str(npz["graph_json"]))
        params = {k[2:]: npz[k] for k in npz.files if k.startswith("p/")}
    return graph, params


def check(graph: dict) -> None:
    """Raise UnsupportedNetError unless MPCB's packing can express the network."""
    nodes = graph["nodes"]
    shape = {graph.get("input_name", "input"): tuple(graph["input_shape"])}
    first = nodes[0]
    if first["op"] != "conv2d":
        raise UnsupportedNetError(
            "the network must start with a convolution (MPCB packs the input for it)"
        )
    for n in nodes:
        a, op = n["attrs"], n["op"]
        x = shape[n["inputs"][0]]
        pow2 = not any(d & (d - 1) for d in x[1:])
        if op in ("conv2d", "avgpool", "global_avgpool") and len(x) == 3 and not pow2:
            raise UnsupportedNetError(
                f"{n['name']}: feature map {x[1]}x{x[2]} is not a power of two"
            )
        if op == "conv2d":
            k, s, p = a["kernel"], a["stride"], a["padding"]
            if p != (k - 1) // 2 or k % 2 == 0:
                raise UnsupportedNetError(
                    f"{n['name']}: only 'same' padding (odd kernel) is supported"
                )
            if s not in (1, 2):
                raise UnsupportedNetError(f"{n['name']}: stride {s}")
            g = a["groups"]
            if g != 1 and not (g == a["in_channels"] == a["out_channels"]):
                raise UnsupportedNetError(f"{n['name']}: grouped (non-depthwise) convolution")
            out = (a["out_channels"], x[1] // s, x[2] // s)
        elif op == "avgpool":
            k, s, p = a["kernel"], a["stride"], a["padding"]
            if p or s != k or k & (k - 1):
                raise UnsupportedNetError(f"{n['name']}: average pool {k}/{s}/{p}")
            out = (x[0], x[1] // k, x[2] // k)
        elif op == "global_avgpool":
            out = (x[0], 1, 1)
        elif op == "flatten":
            out = (math.prod(x),)
        elif op == "dense":
            out = (a["out_features"],)
        elif op in ("act", "add"):
            out = x
            if op == "act" and a["kind"] not in ("square", "cheb", "orion_relu"):
                raise UnsupportedNetError(f"{n['name']}: activation {a['kind']}")
        else:
            raise UnsupportedNetError(f"{n['name']}: operation {op}")
        shape[n["name"]] = out


# -- activations (same arithmetic as fhe_dnn_bench/models/activations.py) --------------


def cheb_eval(u, coeffs):
    coeffs = [float(c) for c in coeffs]
    degree = max((i for i, c in enumerate(coeffs) if c != 0.0), default=0)
    t = {1: u}

    def cheb_t(k):
        if k not in t:
            if k % 2 == 0:
                h = cheb_t(k // 2)
                t[k] = h * (h + h) + (-1.0)
            else:
                a, b = cheb_t((k + 1) // 2), cheb_t((k - 1) // 2)
                t[k] = a * (b + b) + u * (-1.0)
        return t[k]

    acc = None
    for k in range(1, degree + 1):
        if coeffs[k] == 0.0:
            continue
        term = cheb_t(k) * coeffs[k]
        acc = term if acc is None else acc + term
    return acc + coeffs[0] if coeffs[0] != 0.0 else acc


def activation(kind: str, x, packed):
    """f(BB u) / BB on a value u = x / BB."""
    if kind == "square":
        return (x * x) * BB
    c = np.asarray(packed, dtype=np.float64)
    if kind == "cheb":
        scale, shift = float(c[0]) * BB, float(c[1])
        u = x * scale
        if shift != 0.0:
            u = u + shift
        return cheb_eval(u, c[2:] / BB)
    if kind == "orion_relu":
        n = int(c[1])
        degrees = [int(d) for d in c[2 : 2 + n]]
        s, pos = x * (float(c[0]) * BB), 2 + n
        for d in degrees:
            s = cheb_eval(s, c[pos : pos + d + 1])
            pos += d + 1
        return x * s  # relu(BB u) / BB = u * S(BB u / P)
    raise UnsupportedNetError(kind)


# -- program ---------------------------------------------------------------------------


def _ns_conv(a: dict) -> SimpleNamespace:
    k, s = a["kernel"], a["stride"]
    return SimpleNamespace(
        kernel_size=(k, k),
        stride=(s, s),
        in_channels=a["in_channels"],
        out_channels=a["out_channels"],
    )


def initial_shapes(graph: dict, nt: int) -> dict:
    _c, h, w = graph["input_shape"]
    return {"nt": nt, "bb": BB, "ko": 1, "ho": h, "wo": w}


def build(graph: dict, params: dict, nt: int, x0, comment=lambda s: None):
    """Replay the network with MPCB on x0 (an object array of ciphertexts or tensors)."""
    import torch
    from poly import MPCB

    def tens(a):
        return torch.tensor(np.asarray(a, dtype=np.float64), dtype=torch.double)

    env = {graph.get("input_name", "input"): ("mp", x0, initial_shapes(graph, nt))}
    for n in graph["nodes"]:
        name, op, a = n["name"], n["op"], n["attrs"]
        kind, x, shapes = env[n["inputs"][0]]
        if op == "conv2d":
            sh = MPCB.CascadeConv(shapes, _ns_conv(a))
            close = MPCB.shapeClosure(**sh)
            w = tens(params[f"{name}.weight"])
            bias = (
                tens(params[f"{name}.bias"])
                if a["bias"]
                else torch.zeros(a["out_channels"], dtype=torch.double)
            )
            ones = torch.ones(a["out_channels"], dtype=torch.double)
            if a["groups"] == 1:
                y = close["MPCB"](name, x, w, ones, bias)
            else:
                y = close["DW"](name, x, w, ones, bias)
            env[name] = ("mp", y, sh)
        elif op == "avgpool":
            y, sh = x, shapes
            for i in range(int(math.log2(a["kernel"]))):
                sh = MPCB.CascadeMax(sh, SimpleNamespace(kernel_size=2, stride=2))
                close = MPCB.shapeClosure(**sh)
                y = close["MA"](f"{name}_{i}", y)
            env[name] = ("mp", y, sh)
        elif op == "global_avgpool":
            sh = MPCB.CascadePool(shapes)
            close = MPCB.shapeClosure(**sh)
            env[name] = ("vec", close["AP"](name, x), sh)
        elif op == "flatten":
            env[name] = ("vec" if kind == "vec" else "mpflat", x, shapes)
        elif op == "dense":
            w = tens(params[f"{name}.weight"])
            if kind == "mpflat":
                w = MPCB.Reshape(w, shapes)
            bias = (
                tens(params[f"{name}.bias"])
                if a["bias"]
                else torch.zeros(a["out_features"], dtype=torch.double)
            )
            out_f, in_f = w.shape
            if out_f <= in_f:
                y = MPCB.Linear(name, x, w, bias / BB, nt)
            else:  # MPCB.Linear assumes out <= in (its input is duplicated only once)
                y = expanding_linear(name, x, w, bias / BB, nt, comment)
            env[name] = ("vec", y, shapes)
        elif op == "act":
            comment(f"// poly@{name}")
            y = np.empty(len(x), dtype=object)
            for i, v in enumerate(x):
                y[i] = (
                    v
                    if isinstance(v, MPCB.Empty)
                    else activation(a["kind"], v, params.get(f"{name}.coeffs"))
                )
            env[name] = (kind, y, shapes)
        elif op == "add":
            other = env[n["inputs"][1]][1]
            comment(f"// add@{name}")
            y = np.empty(len(x), dtype=object)
            for i in range(len(x)):
                y[i] = x[i] + other[i]
            env[name] = (kind, y, shapes)
        else:
            raise UnsupportedNetError(op)
    return env[graph["nodes"][-1]["name"]][1]


def expanding_linear(name, A, W, bias, nt, comment):
    """y = W x for out > in by diagonals (in rotations): y_j = sum_k W[j, (j+k) % in] x[(j+k) % in].

    The input (first `in` slots) is masked, then repeated with period `in` until it covers
    in + out slots, so every rotation reads a valid copy.
    """
    import torch
    from poly import MPCB

    out_f, in_f = W.shape
    reps = 1
    while reps * in_f < in_f + out_f:
        reps *= 2
    if reps * in_f > nt:
        raise UnsupportedNetError(f"{name}: dense {in_f}->{out_f} does not fit {nt} slots")
    comment(f"// linear@{name}")
    mask = torch.zeros(nt, dtype=torch.double)
    mask[:in_f] = 1.0
    xr = A[0] * mask
    step = in_f
    while step < reps * in_f:
        xr = xr + MPCB.roll(xr, step)
        step *= 2
    j = torch.arange(out_f)
    acc = None
    for k in range(in_f):
        d = torch.zeros(nt, dtype=torch.double)
        d[:out_f] = W[j, (j + k) % in_f]
        term = (xr if k == 0 else MPCB.roll(xr, -k)) * d
        acc = term if acc is None else acc + term
    b = torch.zeros(nt, dtype=torch.double)
    b[:out_f] = bias
    R = np.empty((1,), dtype=object)
    R[0] = acc + b
    return R


def pack_input(graph: dict, nt: int, image: np.ndarray) -> np.ndarray:
    """The input vector(s) MPCB's MultParPack makes for the first convolution."""
    import torch
    from poly import MPCB

    first = graph["nodes"][0]
    sh = MPCB.CascadeConv(initial_shapes(graph, nt), _ns_conv(first["attrs"]))
    close = MPCB.shapeClosure(**sh)
    x = torch.tensor(image[None], dtype=torch.double)
    packed = close["MPP"]("input", x)
    return np.asarray(packed, dtype=np.float64)


# -- modes -----------------------------------------------------------------------------


def mode_input(graph, nt, inputs: np.ndarray, out: Path) -> None:
    d = out / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(inputs):
        vec = pack_input(graph, nt, img)
        if vec.shape[0] != 1:
            raise UnsupportedNetError(
                f"input packs into {vec.shape[0]} ciphertexts; Orbit's runtime takes one"
            )
        with open(d / f"input{i}.txt", "w") as f:
            f.write(f"{vec.shape[1]}\n")
            f.writelines(f"{v!r}\n" for v in vec[0])


def mode_plain(graph, params, nt, inputs: np.ndarray, out_len: int) -> list[list[float]]:
    """Run the program on tensors: rotate = torch.roll, unused slots = Empty -> operand."""
    import torch
    from poly import MPCB

    class PlainEmpty:
        def __add__(self, other):
            return other

        __radd__ = __iadd__ = __add__

    MPCB.Empty = PlainEmpty
    MPCB.roll = lambda A, i: torch.roll(A, i)
    results = []
    for img in inputs:
        packed = pack_input(graph, nt, img)
        x0 = np.empty(packed.shape[0], dtype=object)
        for i in range(packed.shape[0]):
            x0[i] = torch.tensor(packed[i], dtype=torch.double)
        y = build(graph, params, nt, x0)
        results.append((np.asarray(y[0], dtype=np.float64)[:out_len] * BB).tolist())
    return results


def mode_trace(graph, params, nt, out: Path, name: str) -> None:
    import hecate as hc

    out.mkdir(parents=True, exist_ok=True)

    def program(ctxt):
        x0 = np.empty((1,), dtype=object)
        x0[0] = ctxt
        y = build(graph, params, nt, x0, comment=hc.add_comment)
        return y[0]

    program.__name__ = name
    hc.func("c")(program)
    traced = Path(hc.save(str(out), str(out)))
    # Orbit reads block comments propagated onto each line (frontend/gen_all_mlirs.sh).
    import os

    sys.path.insert(0, os.path.join(os.environ["ORBIT_ROOT"], "frontend", "dacapo_patch", "python"))
    from propagate_comments import propagate_block_comments

    final = out / f"{name}.mlir"
    propagate_block_comments(str(traced), str(final))
    cst = sorted(out.glob("*.cst"))
    if not cst:
        raise RuntimeError("the front end wrote no constants file")
    cst[-1].replace(out / f"{name}_hecate.cst")
    print(json.dumps({"mlir": str(final), "cst": str(out / f"{name}_hecate.cst")}))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("mode", choices=["check", "trace", "input", "plain"])
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--slots", type=int, required=True, help="CKKS slots (N/2)")
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--name", default="net")
    ap.add_argument("--inputs", type=Path, help=".npy of inputs (count, C, H, W)")
    ap.add_argument("--out-len", type=int, default=10)
    args = ap.parse_args()
    graph, params = load_net(args.net)
    try:
        check(graph)
        if args.mode == "check":
            print(json.dumps({"supported": True}))
        elif args.mode == "trace":
            mode_trace(graph, params, args.slots, args.out, args.name)
        elif args.mode == "input":
            mode_input(graph, args.slots, np.load(args.inputs), args.out)
        else:
            print(
                json.dumps(
                    mode_plain(graph, params, args.slots, np.load(args.inputs), args.out_len)
                )
            )
    except UnsupportedNetError as exc:
        print(json.dumps({"supported": False, "reason": str(exc)}))
        sys.exit(3)


if __name__ == "__main__":
    main()
