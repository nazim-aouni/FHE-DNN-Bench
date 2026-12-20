"""Shared model graphs: architecture, synthetic weights, calibration and reference outputs.

    graph = build_graph(spec)          # architecture for the spec and its variant
    params = model_params(spec)        # seeded weights + calibrated derived values (cached)
    inputs, outputs = model_reference(spec)

Weights are synthetic and deterministic (SplitMix64, `fhe_dnn_bench.weights`): no trained
model is needed for the fixed-model track, where precision against the plaintext
reference is the quality metric. BatchNorm statistics are calibrated on the benchmark
inputs, so activations keep a realistic scale through deep networks.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import socket
from pathlib import Path

import numpy as np

from fhe_dnn_bench.models.ir import Graph, Node, Param
from fhe_dnn_bench.models.reference import forward
from fhe_dnn_bench.models.zoo import BUILDERS
from fhe_dnn_bench.spec import BenchSpec
from fhe_dnn_bench.weights import DATA_DIR, uniform

__all__ = [
    "Graph",
    "Node",
    "Param",
    "build_graph",
    "forward",
    "model_inputs",
    "model_params",
    "model_reference",
]

#: Bump when generation or calibration changes, to invalidate cached weights.
GENERATOR_VERSION = 1

_INIT_RANGES = {
    "bias": (-0.1, 0.1),
    "bn_weight": (0.5, 1.5),
    "bn_bias": (-0.1, 0.1),
    "embedding": (-0.1, 0.1),
}


def build_graph(spec: BenchSpec) -> Graph:
    """The spec's architecture at its (variant-merged) base point."""
    if spec.torch_model is not None:  # Orion Table 2 networks, converted (orion_graph.py)
        from fhe_dnn_bench.models import orion_graph

        return orion_graph.load(spec)[0]
    if spec.architecture is None:
        if spec.layers and all(layer.op in ("dense", "square", "dot") for layer in spec.layers):
            layers = [layer.model_dump() for layer in spec.layers]
            return BUILDERS["layers"](layers, tuple(spec.input_shape), spec.id)
        raise ValueError(f"{spec.id}: no architecture declared")
    kwargs = {k: v for k, v in spec.architecture.items() if k != "builder"}
    kwargs.update(spec.base_variant)
    return BUILDERS[spec.architecture["builder"]](**kwargs)


def _cache_key(spec: BenchSpec) -> str:
    payload = json.dumps(
        {
            "id": spec.id,
            "architecture": spec.architecture,
            "variant": spec.base_variant,
            "weights": spec.weights_generator.model_dump() if spec.weights_generator else None,
            "inputs": spec.inputs_generator.model_dump() if spec.inputs_generator else None,
            "version": GENERATOR_VERSION,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def model_inputs(spec: BenchSpec, graph: Graph | None = None) -> np.ndarray:
    gen = spec.inputs_generator
    if gen is None:
        raise ValueError(f"{spec.id}: no inputs_generator declared")
    shape = (graph or build_graph(spec)).input_shape
    return uniform(gen.seed, (gen.count, *shape), gen.low, gen.high)


def _draw(param: Param, seed: int) -> np.ndarray:
    if param.init == "weight":
        bound = math.sqrt(3.0 / max(param.fan_in, 1))  # variance preserving
        return uniform(seed, param.shape, -bound, bound)
    if param.init in _INIT_RANGES:
        low, high = _INIT_RANGES[param.init]
        return uniform(seed, param.shape, low, high)
    raise ValueError(f"{param.name}: cannot draw init '{param.init}'")


def _generate(
    spec: BenchSpec, graph: Graph
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    gen = spec.weights_generator
    if gen is None:
        raise ValueError(f"{spec.id}: no weights_generator declared")
    params: dict[str, np.ndarray] = {}
    for offset, p in enumerate(graph.params()):
        if p.init != "derived":
            params[p.name] = _draw(p, gen.seed + offset)
    inputs = model_inputs(spec, graph)
    forward(graph, params, inputs, calibrate=True)
    missing = [p.name for p in graph.params() if p.name not in params]
    if missing:
        raise RuntimeError(f"{spec.id}: calibration left {missing[:5]} unset")
    outputs = forward(graph, params, inputs)
    return params, inputs, outputs


def _load_or_build(spec: BenchSpec, cache: Path) -> dict[str, np.ndarray]:
    path = cache / f"{spec.id}-{_cache_key(spec)}.npz"
    if path.exists():
        with np.load(path) as npz:
            return {k: npz[k] for k in npz.files}
    graph = build_graph(spec)
    params, inputs, outputs = _generate(spec, graph)
    arrays = {**{f"param/{k}": v for k, v in params.items()}, "inputs": inputs, "outputs": outputs}
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temporary name: parallel jobs may generate the same model at once; each
    # writes the same deterministic content and the atomic rename keeps one copy.
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{socket.gethostname()}.tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return arrays


def _build_cache(spec: BenchSpec, cache: Path) -> None:
    _load_or_build(spec, cache)


def ensure_cached(spec: BenchSpec, cache: Path = DATA_DIR / "models") -> None:
    """Generate the model's weights and reference in a child process if not cached.

    Calibration of a large network (YOLOv1, Swin) needs GBs of RAM. Doing it in a
    child keeps it out of the measuring process, whose peak RSS is reported as the
    compiler's ``peak_ram_mib``.
    """
    if (cache / f"{spec.id}-{_cache_key(spec)}.npz").exists():
        return
    ctx = multiprocessing.get_context("spawn")
    child = ctx.Process(target=_build_cache, args=(spec, cache))
    child.start()
    child.join()
    if child.exitcode != 0:
        raise RuntimeError(f"{spec.id}: model generation failed (exit code {child.exitcode})")


def model_params(spec: BenchSpec, cache: Path = DATA_DIR / "models") -> dict[str, np.ndarray]:
    arrays = _load_or_build(spec, cache)
    return {k.removeprefix("param/"): v for k, v in arrays.items() if k.startswith("param/")}


def model_reference(
    spec: BenchSpec, cache: Path = DATA_DIR / "models"
) -> tuple[np.ndarray, np.ndarray]:
    arrays = _load_or_build(spec, cache)
    return arrays["inputs"], arrays["outputs"]
